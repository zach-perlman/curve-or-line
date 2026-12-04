"""Model passes, all through hooks.forward: reads, readouts and KL per row; every arm x lambda x target on the same
rows, hook, layer and positions (steer_eval); off-line patches against random subspaces; discreteness in fp32."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch

from curveline import hooks, readouts, steer
from curveline.analysis import LAMBDA_ARMS, PARTS, bracket, mean_ci
from curveline.prompts import Row, levels_of
from curveline.readouts import Readout

EditFn = Callable[[Any], Any]


def _groups(objs: Sequence[Any]) -> list[list[int]]:
    """Indices grouped by object identity (None skipped), in first-seen order."""
    out: dict[int, list[int]] = {}
    for i, o in enumerate(objs):
        if o is not None:
            out.setdefault(id(o), []).append(i)
    return list(out.values())


def _edits(layer: int, fns: Sequence[EditFn | None], rows: Sequence[Row]) -> list[hooks.Edit]:
    """One Edit per distinct fn over the rows that use it, each from its row's read position on."""
    start = torch.tensor([r.read_at for r in rows])
    out = []
    for js in _groups(fns):
        fn = fns[js[0]]
        assert fn is not None
        out.append(hooks.Edit(layer, fn, rows=torch.tensor(js), start=start))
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
    fn_of: Callable[[int], EditFn | None] | None = None,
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
    mults: Sequence[float] = (),
    table: dict,
    by: np.ndarray | None = None,
    period: float | None = None,
    prompt_rows: dict[float, list[Row]] | None = None,
    neutral_prompt_rows: dict[float, list[Row]] | None = None,
    extra: dict[str, Callable[[float, float], EditFn]] | None = None,
    snap: dict[float, str] | None = None,
    random_dirs: int = 1,
    budgets: Sequence[float] = (),
    anchor_targets: Sequence[float] = (),
    calib_rows: int = 16,
    axis: str = "neutral",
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
    pick, else as both PARTS snap_lo and snap_hi); `extra` arms are (target, lam) -> edit (pipeline.extra_arms:
    oracle, curve_shuffled); additive uses mults: alpha = mult x (s(target) - s(row level)) along the line direction
    (neutral and QA rows: the rms of that). "random" runs as random_0 .. random_{random_dirs - 1} (seeds seed + k;
    analysis takes the median), each direction at each target only at the lambdas `calibrate` keeps for `budgets`
    plus the anchor (the prompting arm's mean KL on neutral prompts at `anchor_targets`) on `calib_rows` rows of the
    `axis` (every lambda when no budget is given)."""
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

    def run(fn_of: Callable[[int], EditFn | None], other_fn: EditFn | None) -> tuple[np.ndarray, ...]:
        r = measure(model, tok, rows, ros=ros, layer=layer, fn_of=fn_of, clean=clean["lp"], bs=bs)
        kn = measure(model, tok, neutral, layer=layer, fn_of=lambda i: other_fn, clean=clean_n, bs=bs)["kl"]
        acc = np.zeros(0)
        if qa:
            acc = correct(measure(model, tok, qa, layer=layer, fn_of=lambda i: other_fn, keep=True, bs=bs)["lp"])
        return r["value"], r["kl"], kn, acc

    def lam_arm(name: str, fn_at: Callable[[float], EditFn], h: float) -> None:
        for lam in lams:
            fn = fn_at(lam)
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
            elif arm == "additive":
                shift = {q: steer.step(fit, h) - steer.step(fit, q) for q in set(src.tolist())}
                rms = math.sqrt(float(np.mean([shift[q] ** 2 for q in src.tolist()])))
                for m in mults:
                    fns = {q: steer.add_fn(fit.direction, m * s) for q, s in shift.items()}
                    add(arm, m, h, *run(lambda i, fns=fns: fns[src[i]], steer.add_fn(fit.direction, m * rms)))
            elif arm == "prompting" and prompt_rows is not None and h in prompt_rows:
                p = measure(model, tok, prompt_rows[h], ros=ros, clean=clean["lp"], bs=bs)
                kn = np.full(len(neutral), math.nan)  # no neutral rows carry this prompt: its KL there is unknown
                if neutral_prompt_rows is not None and h in neutral_prompt_rows:
                    kn = measure(model, tok, neutral_prompt_rows[h], clean=clean_n, bs=bs)["kl"]
                    prompt_kl[h] = float(np.mean(kn))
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
    """Off-line component patches against random subspaces of the same dimension, inside and outside the top activation
    PCs (steer.offline_fns, steer.random_subspace_fns). Sufficiency: rows at their own level get a target level's
    component (target_acts: real activations at that level); effect = unsteered error - patched error (positive =
    moved toward the target). Full patch: the whole state replaced by target_acts. Necessity: the off-line component
    mean-ablated; effect = error against the row's own level, after - before. CIs: bootstrap over `clusters` (default
    the rows' templates) within `strata`, small-G t check (mean_ci). `beyond_random`: both sufficiency
    offline-minus-random lower 95% bounds exceed `floor` (readout units; params.patch_floor), never merely 0."""
    src = levels_of(rows)
    tmpl = np.array([r.template for r in rows]) if clusters is None else np.asarray(clusters)
    v0 = measure(model, tok, rows, ros=ros, bs=bs)["value"]

    def err(v: np.ndarray, lv: np.ndarray) -> np.ndarray:
        return readouts.target_error(v, lv, table, by, period=period)

    def run(fn: EditFn) -> np.ndarray:
        return measure(model, tok, rows, ros=ros, layer=layer, fn_of=lambda i: fn, bs=bs)["value"]

    def randoms(t: np.ndarray, part: int, where: str) -> list[EditFn]:
        fns = []
        for s in range(n_random):
            try:
                fns.append(steer.random_subspace_fns(fit, t, seed + 1 + s, where=where)[part])
            except ValueError:  # no room for a random subspace there (tiny d)
                return []
        return fns

    def mean_of(fns: list[EditFn], lv: np.ndarray) -> np.ndarray:
        return np.mean([err(run(f), lv) for f in fns], 0) if fns else np.full(len(rows), math.nan)

    suff: dict[str, list[np.ndarray]] = {"full": [], "offline": [], "random_inside": [], "random_outside": []}
    for h in targets:
        lv = np.full(len(rows), h)
        e0 = err(v0, lv)
        t = target_acts[h]
        suff["full"].append(e0 - err(run(steer.replace_fn(t, 1.0)), lv))
        suff["offline"].append(e0 - err(run(steer.offline_fns(fit, t)[0]), lv))
        for where in ("inside", "outside"):
            suff[f"random_{where}"].append(e0 - mean_of(randoms(t, 0, where), lv))
    e_own = err(v0, src)
    nec = {"offline": err(run(steer.offline_fns(fit, fit.mean)[1]), src) - e_own}
    for where in ("inside", "outside"):
        nec[f"random_{where}"] = mean_of(randoms(fit.mean, 1, where), src) - e_own
    T = len(targets)
    st = None if strata is None else np.asarray(strata)
    out: dict[str, Any] = {
        "dim": int(len(fit.pca) - 1),
        "n_random": n_random,
        "floor": floor,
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


def discreteness(
    model: Any,
    tok: Any,
    *,
    layer: int,
    fit: steer.Fit,
    rows: Sequence[Row],
    ros: Sequence[Readout],
    acts: np.ndarray,
    per_step: int = 4,
    bs: int = 8,
) -> dict[str, Any]:
    """Spokes-style local sensitivity along the curve arm's path (the state at the read position replaced by the
    path point at t): total-variation distance of the next-token distribution between neighbouring t, per unit t,
    averaged over rows (run the model in fp32: bf16 rounding dominates finite differences), and the occupancy of
    real rows (`acts`) along the path (nearest path point in the fit's PCA coordinates)."""
    lv = fit.levels
    dt = float(np.min(np.diff(lv))) / per_step
    grid = np.arange(lv[0], lv[-1] + dt / 2, dt)
    pts = np.stack([steer.target(fit, "curve", t) for t in grid])
    prev, sens, readout = None, [], []
    for p in pts:
        fn = steer.replace_fn(p, 1.0)
        r = measure(model, tok, rows, ros=ros, layer=layer, fn_of=lambda i, fn=fn: fn, keep=True, bs=bs)
        probs = r["lp"].exp()
        if prev is not None:
            sens.append(float(0.5 * (probs - prev).abs().sum(-1).mean()) / dt)
        prev = probs
        readout.append(float(np.nanmean(r["value"])))
    path = (pts - fit.mean) @ fit.pca.T
    coords = (np.asarray(acts, float) - fit.mean) @ fit.pca.T
    nearest = np.argmin(((coords[:, None, :] - path[None, :, :]) ** 2).sum(-1), 1)
    occupancy = np.bincount(nearest, minlength=len(grid))
    return {
        "t": ((grid[1:] + grid[:-1]) / 2).tolist(),
        "sensitivity": sens,
        "grid": grid.tolist(),
        "readout": readout,
        "bins": grid.tolist(),
        "occupancy": occupancy.tolist(),
        "n_rows": len(rows),
        "n_occupancy": len(coords),
        "dtype": str(next(model.parameters()).dtype),
    }


def persistence(
    model: Any,
    tok: Any,
    *,
    layer: int,
    n_layers: int,
    fit: steer.Fit,
    rows: Sequence[Row],
    fns: dict[str, EditFn],
    offsets: Sequence[int] = (4, 8),
    bs: int = 8,
) -> dict[str, Any]:
    """How much of each edit survives `offsets` layers later, for its u-component and its off-line component
    (steer.offline_basis): sum <P d_L, P d_L+o> / sum ||P d_L||^2 over rows, d the edited minus the clean state at the
    read position and P the projection; 1 = carried unchanged, 0 = gone (None: the edit has no such component)."""
    later = [layer + o for o in offsets if layer + o < n_layers]
    read = [layer, *later]
    clean = measure(model, tok, rows, read_layers=read, bs=bs)["acts"]
    basis = {"u": fit.direction[None, :], "offline": steer.offline_basis(fit)}
    out: dict[str, Any] = {}
    for arm, fn in fns.items():
        acts = measure(model, tok, rows, layer=layer, fn_of=lambda i, fn=fn: fn, read_layers=read, bs=bs)["acts"]
        d = {ly: acts[ly].astype(float) - clean[ly] for ly in read}
        out[arm] = {}
        for name, P in basis.items():
            a0 = d[layer] @ P.T
            den = float((a0**2).sum())
            out[arm][name] = {
                str(ly - layer): float(((d[ly] @ P.T) * a0).sum() / den) if den > 1e-12 else None for ly in later
            }
    return {"offsets": [ly - layer for ly in later], "arms": out, "n_rows": len(rows)}
