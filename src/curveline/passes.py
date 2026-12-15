"""Model passes, all through the block-output hooks: reads, readouts and KL per row; every arm x lambda x target on
the same rows, hook, layer and positions (steer_eval); off-line patches on top of the one-direction edit against
norm-matched random directions (patching); Spokes-style discreteness along the curve (discreteness).

An edit per row (`fn_of(i)`) is an EditFn, applied at `layer` from the row's read position on, or a Scope: fns at
several layers, from `back` tokens before the read position (or at an absolute position `at`), for `span` positions
(None: every later one). Rows sharing one EditFn / Scope object share one hooks.Edit. A patch (patch_edit) is a Scope
spanning the prompt from the read position to its end whose fn returns a donor's block outputs there (suffix_reads);
the ablation (ablate_edit) sets u's coordinate there to per-offset means; steer_eval runs both as `patches`.

Edited passes run on the prompt cache (curveline.cache; USE_CACHE): each row's prompt up to the first position any
condition edits runs once, then every condition as a batched suffix forward. measure_many runs many conditions on the
same rows that way (steer_eval, calibrate, patching and discreteness batch all theirs); measure with an edit is
measure_many with one. KL is then taken against the unedited rows of the same batch, so prefix / suffix kernel
differences cancel (the `clean` log-probs passed in only say KL is wanted). Unedited passes (clean, harvest, the
prompting arm's own prompts) run whole prompts through hooks.forward (_measure_direct). CURVELINE_NO_CACHE=1 in the
environment runs everything that way (the box check compares the two). A second-pass readout's appended variants (the
0-100 report's tens digits, an opening's prefixes) run as cache forks on the suffix's cache (cache.Job.forks) where
the suffix has at least cache.FORK_MIN_SUFFIX tokens; by default (cache.FORK off unless CURVELINE_FORK=1, or fork=False) one suffix runs per
variant instead, bit for bit the earlier path."""

from __future__ import annotations

import itertools
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch

from curveline import cache, hooks, memory, readouts, stats, steer
from curveline.analysis import COLLATERAL_SETS, LAMBDA_ARMS, PARTS, bracket, collateral_axis, mean_ci, target_values
from curveline.models import d_model
from curveline.prompts import Row, levels_of
from curveline.readouts import Readout

EditFn = Callable[[Any], Any]
USE_CACHE = os.environ.get("CURVELINE_NO_CACHE", "").strip().lower() not in ("1", "true", "yes")
RANDOM_PC_SEED = 1000  # random_pc direction k is seeded seed + 1000 + k in every fold (random's are seed + k)
# the patch test's norm-matched nulls (steer.random_direction): the first two gate beyond_random; inside_pc8
# (the random_pc arm's space, the top PCs only) is descriptive
PATCH_NULLS = ("inside", "outside", "inside_pc8")
# tokens per whole-prompt forward once a chunk grows past bs rows (max_bs): a forward of a few thousand tokens already
# keeps the GPU busy, so longer rows gain nothing from more rows per forward and only add memory risk
PLAIN_TOKENS = 16384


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
    """Readouts next_probs completes with a second forward: two-digit answers, a tool's name after the call, a choice
    between tools, and the whole token paths of p_refuse's and p_abstain's openings (Readout.second_pass)."""
    return ro.second_pass


def label_mass(probs: np.ndarray, extras: int = 0) -> np.ndarray:
    """The label mass of rows of label probabilities [n, k] (next_probs / combine's columns): their total, the share's
    denominator or the probability that the reply is one of the answers (digits: 0..max_n, as exp03's digit_mass); nan
    for a one-label readout (p_refuse, p_abstain's openings: a probability, not a share). A value read off a small mass
    says little (exp10 label_mass, the screen's "readable" leg)."""
    p = np.asarray(probs, float)
    if extras:  # a readout's recorded extra columns (Readout.extras) are not labels
        p = p[:, : p.shape[1] - extras]
    return p.sum(1) if p.ndim == 2 and p.shape[1] > 1 else np.full(len(p), math.nan)


def _values(logits: torch.Tensor, ros: Sequence[Readout]) -> tuple[np.ndarray, np.ndarray]:
    """Readout value of each row from its next-token logits (second-pass readouts are left nan for next_probs), and the
    label mass (label_mass) of every multi-label readout, shares and to_level ones (digits, months) alike."""
    p = logits.softmax(-1)
    out, mass = np.full(len(ros), math.nan), np.full(len(ros), math.nan)
    for idx in _groups(ros):
        ro = ros[idx[0]]
        if _second_pass(ro):
            continue
        probs = np.stack([p[idx][:, sorted(set(ids))].sum(-1).double().numpy() for ids in ro.candidates.values()], -1)
        out[idx] = ro.value(probs)
        mass[idx] = label_mass(probs, ro.extras)
    return out, mass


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
    max_bs: int | None = None,
) -> dict[str, Any]:
    """One pass over rows with edit fn_of(i) at `layer` (None: unsteered): readout values, KL(steered || clean) at the
    last position, fp32 reads at each row's read position, and the log-probs (keep); every output in the rows' own
    order. With an edit (and USE_CACHE): measure_many with one condition, KL against the same batch's unedited rows
    (`clean` [n, V] only says KL is wanted); without: whole prompts, KL against `clean`, up to max_bs rows per forward
    for short prompts (_measure_direct; params.plain_bs)."""
    if fn_of is None or not USE_CACHE:
        return _measure_direct(model, tok, rows, ros=ros, layer=layer, fn_of=fn_of, clean=clean,
                               read_layers=read_layers, keep=keep, bs=bs, max_bs=max_bs)  # fmt: skip
    out = measure_many(model, tok, rows, [fn_of], ros=ros, layer=layer, kl=clean is not None,
                       read_layers=read_layers, keep=keep, bs=bs)[0]  # fmt: skip
    return {k: out[k] for k in ("value", "mass", "kl", "acts", "lp")}


def _first(f: EditFn | Scope, row: Row) -> int:
    """First position edit f touches in `row` (negative, from the end of its ids); a plain fn: the read position. A
    Scope's positive `at` is a position in the row's own ids."""
    if isinstance(f, Scope):
        if f.at is not None:
            return f.at if f.at < 0 else f.at - len(row.ids)
        return row.read_at - f.back
    return row.read_at


def _need(f: EditFn | Scope | None, row: Row) -> int:
    """Suffix the prompt cache must recompute for edit f on `row`: from its first edited position or the read
    position, whichever is earlier (reads and the readout sit at or after the read position)."""
    return -row.read_at if f is None else -min(row.read_at, _first(f, row))


def _row_edits(layer: int, f: EditFn | Scope | None, row: Row, shift: int) -> list[hooks.Edit] | None:
    """f as hooks.Edits for one cache job (rows ignored): starts negative from the end of the job's ids, which carry
    `shift` appended tokens after the prompt (a second-pass readout), so they name the same prompt tokens."""
    if f is None:
        return None
    start = _first(f, row) - shift
    if isinstance(f, Scope):
        return [hooks.Edit(ly, fn, start=start, span=f.span) for ly, fn in f.fns]
    return [hooks.Edit(layer, f, start=start)]


def _job_edits(
    layer: int,
    fns: Sequence[EditFn | Scope | None],
    rows: Sequence[Row],
    job_row: Sequence[int],
    job_shift: Sequence[int],
) -> Callable[[int], list[hooks.Edit] | None]:
    """One condition (fns per row) as a cache condition: job index -> that job's edits (job_shift: the tokens its ids
    carry after the prompt; 0 for a forked job, whose variants are its cache.Job forks)."""

    def edits(j: int) -> list[hooks.Edit] | None:
        i = job_row[j]
        return _row_edits(layer, fns[i], rows[i], job_shift[j])

    return edits


Plan = tuple[tuple[int, ...], tuple[tuple[int, ...], ...], tuple[tuple[tuple[str, int], ...], ...]]


def _fork_plan(ro: Readout, apps: Sequence[tuple[int, ...]]) -> Plan | None:
    """A forked job's reads for a second-pass readout with appended variants `apps`: (prompt logit positions, the
    prompt's last token first; per variant, its fork positions; per variant and second read, where that read is:
    ("p", index into the prompt positions) or ("f", index into the variant's fork positions)). A second read at or
    after the variant's first appended token is read in its fork (its position counts from the end of prompt +
    variant, as second_reads gives it), an earlier one in the prompt's suffix forward. None (no fork) when a variant
    appends nothing or has no read in its fork."""
    prompt: list[int] = [-1]
    per_fork: list[tuple[int, ...]] = []
    where: list[tuple[tuple[str, int], ...]] = []
    for v, app in enumerate(apps):
        k, fpos, src = len(app), [], []
        if not k:
            return None
        for q, _ in readouts.second_reads(ro, v):
            if q >= -k:
                src.append(("f", len(fpos)))
                fpos.append(q)
                continue
            if q + k not in prompt:
                prompt.append(q + k)
            src.append(("p", prompt.index(q + k)))
        if not fpos:
            return None
        per_fork.append(tuple(fpos))
        where.append(tuple(src))
    return tuple(prompt), tuple(per_fork), tuple(where)


def _variants(tok: Any, ros: Sequence[Readout] | None, n: int) -> list[list[tuple[int, ...]]]:
    """Per row, the token tuples appended before reading (one empty tuple for a one-token readout)."""
    if ros is None:
        return [[()] for _ in range(n)]
    return [(readouts.appended(tok, ro) or [()]) if _second_pass(ro) else [()] for ro in ros]


def _cand_sums(p: torch.Tensor, cands: dict[str, list[int]]) -> np.ndarray:
    """[..., n_labels] summed probabilities of each candidate set from probabilities [..., V]."""
    return torch.stack([p[..., sorted(set(ids))].sum(-1) for ids in cands.values()], -1).double().cpu().numpy()


def measure_many(
    model: Any,
    tok: Any,
    rows: Sequence[Row],
    fn_ofs: Sequence[Callable[[int], EditFn | Scope | None]],
    *,
    ros: Sequence[Readout] | None = None,
    layer: int = 0,
    kl: bool = False,
    read_layers: Sequence[int] = (),
    keep: bool = False,
    probe: Callable[[torch.Tensor, np.ndarray], np.ndarray] | None = None,
    bs: int = 8,
    fork: bool | None = None,
    fork_min: int = cache.FORK_MIN_SUFFIX,
) -> list[dict[str, Any]]:
    """measure for many conditions (fn_ofs, each row index -> its edit) on the same rows, via the prompt cache: per
    condition value [n] and mass [n] (ros; label_mass), kl [n] (KL(edited || unedited) at the last prompt position,
    against the unedited rows of the same batch; exactly 0 where the condition gives the row no edit), acts
    {layer: [n, d]} at each row's read position, top1 [n] (argmax next token), probe [n, w]
    (probe(log-probs [m, V], row indices [m]) per batch) and lp [n, V] (keep: memory grows with conditions).
    Second-pass readouts (p_check's tool-call path, two-digit answers, the path openings of p_refuse and p_abstain) read
    the prompt's last position and the appended tokens in one suffix forward per appended variant
    (readouts.second_reads); with several variants and a suffix of at least cache.FORK_MIN_SUFFIX tokens (fork,
    default cache.FORK), the suffix runs once per member and each variant as a cache fork on a copy of its cache
    (cache.Job.forks; _fork_plan). Conditions whose edits start at the same positions share one prefill per row."""
    n, C = len(rows), len(fn_ofs)
    if not USE_CACHE:
        return _many_direct(model, tok, rows, fn_ofs, ros=ros, layer=layer, kl=kl, read_layers=read_layers,
                            keep=keep, probe=probe, bs=bs)  # fmt: skip
    outs = [_blank(n, ros, kl) for _ in range(C)]
    if not n or not C:
        return outs
    fork = cache.FORK if fork is None else fork
    fns = [[f(i) for i in range(n)] for f in fn_ofs]
    apps = _variants(tok, ros, n)
    plans: dict[int, Plan | None] = {}
    if fork and ros is not None:
        for idx in _groups([ro if _second_pass(ro) and len(apps[i]) > 1 else None for i, ro in enumerate(ros)]):
            plans[id(ros[idx[0]])] = _fork_plan(ros[idx[0]], apps[idx[0]])
    classes: dict[tuple[int, ...], list[int]] = {}
    for c in range(C):
        classes.setdefault(tuple(_need(fns[c][i], rows[i]) for i in range(n)), []).append(c)
    firsts: dict[tuple[int, int], np.ndarray] = {}
    seconds: dict[tuple[int, int, int], np.ndarray] = {}
    probes: dict[tuple[int, int], np.ndarray] = {}
    for need, cs in classes.items():
        jobs, job_row, job_var, job_shift = [], [], [], []
        for i, r in enumerate(rows):
            fp = plans.get(id(ros[i])) if ros is not None and need[i] >= fork_min else None
            if fp is not None:  # one job: the prompt, its appended variants as forks (job_var -1)
                jobs.append(cache.Job(list(r.ids), suffix=need[i], logit_pos=fp[0], read_pos=(r.read_at,),
                                      forks=tuple(apps[i]), fork_pos=fp[1]))  # fmt: skip
                job_row.append(i)
                job_var.append(-1)
                job_shift.append(0)
                continue
            for v, app in enumerate(apps[i]):
                k = len(app)
                pos = (-1 - k, *[q for q, _ in readouts.second_reads(ros[i], v)]) if k and ros is not None else (-1,)
                jobs.append(cache.Job(list(r.ids) + list(app), suffix=need[i] + k, logit_pos=pos,
                                      read_pos=(r.read_at - k,)))  # fmt: skip
                job_row.append(i)
                job_var.append(v)
                job_shift.append(k)

        conds = [_job_edits(layer, fns[c], rows, job_row, job_shift) for c in cs]
        for ch in cache.run(model, jobs, conds, pad_id=_pad_id(tok), read_layers=read_layers, prefill_bs=bs):
            if not len(ch.conds):
                continue
            gc = [cs[int(x)] for x in ch.conds]
            ri = np.array([job_row[j] for j in ch.jobs])
            vi = np.array([job_var[j] for j in ch.jobs])
            lg0 = ch.logits[:, :, 0]  # the prompt's last position: readout, KL, top1
            p0 = lg0.softmax(-1)
            kls = ch.kl()[:, :, 0].cpu().numpy() if kl else None
            top = lg0.argmax(-1).cpu().numpy()
            lp0 = lg0.log_softmax(-1) if (keep or probe is not None) else None
            for r in range(len(ri)):
                i, v = int(ri[r]), int(vi[r])
                if v <= 0:  # the first variant's job, or the forked job (its suffix forward reads the prompt)
                    for b, c in enumerate(gc):
                        o = outs[c]
                        o["top1"][i] = top[r, b]
                        if kls is not None:
                            o["kl"][i] = kls[r, b]
                        for ly, a in ch.acts.items():
                            o["acts"].setdefault(ly, np.zeros((n, a.shape[-1]), np.float32))[i] = a[r, b, 0].numpy()
                        if keep and lp0 is not None:
                            if o["lp"] is None:
                                o["lp"] = torch.empty((n, lp0.shape[-1]))
                            o["lp"][i] = lp0[r, b].cpu()
                    if probe is not None and lp0 is not None:
                        pr = probe(lp0[r], np.full(len(gc), i))
                        for b, c in enumerate(gc):
                            probes[(c, i)] = pr[b]
            if ros is not None:
                same: dict[tuple[int, int], list[int]] = {}  # rows of one readout and appended variant read alike
                for r, (i, v) in enumerate(zip(ri.tolist(), vi.tolist(), strict=True)):
                    same.setdefault((id(ros[i]), v), []).append(r)
                for idx in same.values():
                    ro = ros[int(ri[idx[0]])]
                    if not _second_pass(ro):
                        sums = _cand_sums(p0[idx], ro.candidates).reshape(-1, len(ro.candidates))
                        vals = np.asarray(ro.value(sums)).reshape(len(idx), len(gc))
                        mass = label_mass(sums, ro.extras).reshape(len(idx), len(gc))
                        for a, r in enumerate(idx):
                            for b, c in enumerate(gc):
                                outs[c]["value"][ri[r]] = vals[a, b]
                                outs[c]["mass"][ri[r]] = mass[a, b]
                        continue
                    f0 = _cand_sums(p0[idx], ro.candidates)
                    if int(vi[idx[0]]) < 0:  # forked jobs: each variant's second reads, in the prompt or its fork
                        fp = plans[id(ro)]
                        assert fp is not None and ch.forks is not None
                        lg, fk = ch.logits[idx], ch.forks[idx]
                        for v, where in enumerate(fp[2]):
                            f1 = np.prod(np.stack([_cand_sums((lg[:, :, at] if src == "p" else fk[:, :, v, at])
                                                              .softmax(-1), cands)
                                                   for (src, at), (_, cands) in zip(where, readouts.second_reads(ro, v),
                                                                                    strict=True)]), 0)  # fmt: skip
                            for a, r in enumerate(idx):
                                for b, c in enumerate(gc):
                                    seconds[(c, int(ri[r]), v)] = f1[a, b]
                        for a, r in enumerate(idx):
                            for b, c in enumerate(gc):
                                firsts[(c, int(ri[r]))] = f0[a, b]
                        del lg, fk
                        continue
                    reads = readouts.second_reads(ro, int(vi[idx[0]]))  # logit positions 1..; probabilities multiply
                    assert ch.logits.shape[2] == 1 + len(reads)
                    f1 = np.prod(np.stack([_cand_sums(ch.logits[idx][:, :, 1 + q].softmax(-1), cands)
                                           for q, (_, cands) in enumerate(reads)]), 0)  # fmt: skip
                    for a, r in enumerate(idx):
                        for b, c in enumerate(gc):
                            if vi[r] == 0:
                                firsts[(c, int(ri[r]))] = f0[a, b]
                            seconds[(c, int(ri[r]), int(vi[r]))] = f1[a, b]
    if kl:  # a row a condition leaves unedited is its own clean member: KL 0 by definition, not batch rounding
        for c in range(C):
            outs[c]["kl"][[i for i in range(n) if fns[c][i] is None]] = 0.0
    if ros is not None:
        for idx in _groups([ro if _second_pass(ro) else None for ro in ros]):
            ro = ros[idx[0]]
            nv = len(apps[idx[0]])
            for c in range(C):
                first = np.stack([firsts[(c, i)] for i in idx])
                secs = [np.stack([seconds[(c, i, v)] for i in idx]) for v in range(nv)]
                probs = readouts.combine(ro, first, secs)
                outs[c]["value"][idx] = ro.value(probs)
                outs[c]["mass"][idx] = label_mass(probs, ro.extras)
    if probe is not None:
        for c in range(C):
            width = max(len(probes[(c, i)]) for i in range(n))
            outs[c]["probe"] = np.array([[*probes[(c, i)], *[0.0] * (width - len(probes[(c, i)]))] for i in range(n)])
    return outs


def _blank(n: int, ros: Sequence[Readout] | None, kl: bool) -> dict[str, Any]:
    return {"value": np.full(n, math.nan) if ros is not None else None,
            "mass": np.full(n, math.nan) if ros is not None else None, "kl": np.zeros(n) if kl else None,
            "acts": {}, "top1": np.zeros(n, dtype=np.int64), "probe": None, "lp": None}  # fmt: skip


def _many_direct(
    model: Any,
    tok: Any,
    rows: Sequence[Row],
    fn_ofs: Sequence[Callable[[int], EditFn | Scope | None]],
    *,
    ros: Sequence[Readout] | None,
    layer: int,
    kl: bool,
    read_layers: Sequence[int],
    keep: bool,
    probe: Callable[[torch.Tensor, np.ndarray], np.ndarray] | None,
    bs: int,
) -> list[dict[str, Any]]:
    """measure_many without the prompt cache: one whole-prompt pass per condition, KL against one clean pass."""
    n = len(rows)
    clean = _measure_direct(model, tok, rows, keep=True, bs=bs)["lp"] if (kl and n) else None
    outs = []
    for f in fn_ofs:
        o = _blank(n, ros, kl)
        if n:
            r = _measure_direct(model, tok, rows, ros=ros, layer=layer, fn_of=f, clean=clean,
                                read_layers=read_layers, keep=True, bs=bs)  # fmt: skip
            assert r["lp"] is not None
            o.update(value=r["value"], mass=r["mass"], kl=r["kl"], acts=r["acts"], top1=r["lp"].argmax(-1).numpy())
            if probe is not None:
                o["probe"] = probe(r["lp"], np.arange(n))
            o["lp"] = r["lp"] if keep else None
        outs.append(o)
    return outs


def _measure_direct(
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
    max_bs: int | None = None,
) -> dict[str, Any]:
    """measure on whole prompts through hooks.forward (no prompt cache): unedited passes, and every pass when
    USE_CACHE is off. KL against the given clean log-probs.

    Unedited rows that share their ids (the neutral reference: up to 16 read positions of one prompt) run as ONE
    forward that reads every one of their positions: the same forward, so the same numbers as one forward each.
    Prompts are batched in length order (less padding), bs per forward; with max_bs, up to max_bs while a forward
    holds at most PLAIN_TOKENS tokens beyond bs rows. Either way at most what memory.forward_row_bytes says the
    budget holds (memory.budget; no cap on the CPU), halved on a CUDA out-of-memory error (memory.chunks)."""
    n = len(rows)
    value = np.full(n, math.nan) if ros is not None else None
    mass = np.full(n, math.nan) if ros is not None else None
    kl = np.zeros(n) if clean is not None else None
    acts: dict[int, np.ndarray] = {}
    lp_all: torch.Tensor | None = None
    key: dict[tuple[int, ...], int] = {}
    seq = [key.setdefault(tuple(r.ids), len(key)) for r in rows] if fn_of is None else list(range(n))
    members: list[list[int]] = [[] for _ in range(max(seq, default=-1) + 1)]
    for i, u in enumerate(seq):
        members[u].append(i)
    order = sorted(range(len(members)), key=lambda u: len(rows[members[u][0]].ids))
    lengths = [len(rows[members[u][0]].ids) for u in order]
    limit, cfg, top = memory.budget(hooks.device_of(model)), getattr(model, "config", None), max(bs, max_bs or bs)

    def size(start: int) -> int:
        def ok(m: int) -> bool:
            t = lengths[start + m - 1]  # the chunk's longest prompt
            if m > bs and m * t > PLAIN_TOKENS:
                return False
            return limit is None or cfg is None or m * memory.forward_row_bytes(cfg, t) <= limit

        m = min(top, len(order) - start)
        while m > 1 and not ok(m):
            m -= max(1, m // 8)
        return m

    def run(a: int, b: int) -> None:
        us = order[a:b]
        reps = [members[u][0] for u in us]
        chunk = [rows[i] for i in reps]
        ids, mask = hooks.pad_left([r.ids for r in chunk], _pad_id(tok))
        edits = _edits(layer, [fn_of(i) for i in reps], chunk) if fn_of else []
        reads = [sorted({rows[i].read_at for i in members[u]}) for u in us]  # one read per distinct position
        width = max(len(p) for p in reads)
        read_pos = torch.tensor([p + p[:1] * (width - len(p)) for p in reads]) if read_layers else None
        out = hooks.forward(model, ids, mask, read_layers=read_layers, read_pos=read_pos, edits=edits)
        at = [i for u in us for i in members[u]]  # every row of the chunk's prompts, each from its prompt's forward
        src = torch.tensor([j for j, u in enumerate(us) for _ in members[u]])
        col = torch.tensor([reads[j].index(rows[i].read_at) for j, u in enumerate(us) for i in members[u]])
        logits = out.logits[src]
        lp = logits.log_softmax(-1)
        if value is not None and mass is not None and ros is not None:
            value[at], mass[at] = _values(logits, [ros[i] for i in at])
        if kl is not None and clean is not None:
            kl[at] = (lp.exp() * (lp - clean[torch.as_tensor(at)])).sum(-1).clamp_min(0).double().numpy()
        for layer_, x in out.acts.items():
            acts.setdefault(layer_, np.zeros((n, x.shape[-1]), np.float32))[at] = x[src, col].numpy()
        if keep:
            nonlocal lp_all
            lp_all = torch.empty((n, lp.shape[-1])) if lp_all is None else lp_all
            lp_all[torch.as_tensor(at)] = lp

    memory.chunks(len(order), size, run)
    if value is not None and ros is not None:
        for idx in _groups([ro if _second_pass(ro) else None for ro in ros]):
            sub = [rows[i] for i in idx]

            def chunk_edits(local: torch.Tensor, idx: list[int] = idx, sub: list[Row] = sub) -> list[hooks.Edit]:
                fns = [fn_of(idx[j]) if fn_of else None for j in local.tolist()]
                return _edits(layer, fns, [sub[j] for j in local.tolist()])

            probs = readouts.next_probs(model, tok, [r.ids for r in sub], ros[idx[0]], edits=chunk_edits, bs=bs)
            value[idx] = ros[idx[0]].value(probs)
            if mass is not None:
                mass[idx] = label_mass(probs, ros[idx[0]].extras)
    return {"value": value, "mass": mass, "kl": kl, "acts": acts, "lp": lp_all}


def replies(
    model: Any, tok: Any, rows: Sequence[Row], *, tokens: int, end: Sequence[int], bs: int = 8
) -> list[list[int]]:
    """Each row's unsteered greedy reply as token ids, at most `tokens` of them, cut before the first `end` id (EOS
    and end of turn: readouts.end_ids): the teacher-forced continuation collateral KL is measured on."""
    from curveline import generate

    out = generate.generate_ids(model, tok, [list(r.ids) for r in rows], max_new_tokens=tokens, end=end, bs=bs)
    return [r[0] for r in out]


def _kl_rows(lp: torch.Tensor, lp0: torch.Tensor) -> np.ndarray:
    """KL(p || p0) in nats over the last axis, fp64, from log-probs of equal shape."""
    lp, lp0 = lp.double(), lp0.double()
    return (lp.exp() * (lp - lp0)).sum(-1).clamp_min(0).cpu().numpy()


def _split_kl(kl: np.ndarray) -> tuple[float, float, float]:
    """(first, rest mean, rest sum) of per-position KL [1 + L]: the readout token, then the continuation's L."""
    rest = kl[1:]
    return float(kl[0]), float(rest.mean()) if len(rest) else math.nan, float(rest.sum())


def continuation_kl(
    model: Any,
    tok: Any,
    rows: Sequence[Row],
    conts: Sequence[Sequence[int]],
    fn_ofs: Sequence[Callable[[int], EditFn | Scope | None]],
    *,
    layer: int = 0,
    bs: int = 8,
) -> list[dict[str, np.ndarray]]:
    """Per-token KL(edited || unedited) over a teacher-forced continuation (collateral damage): each row's prompt plus
    conts[i] (its unsteered reply: replies), every condition's edit as in measure_many (from the read position on, the
    continuation's positions included, as in steered generation). Per condition: "first" [n] the KL at the prompt's last
    position (the readout token), "rest" [n] the mean KL over the L continuation positions (the distributions after each
    reply token; nan for an empty reply), "rest_sum" [n] their sum. A row a condition leaves unedited has KL 0. Prompt
    cache: one prefill per row, each condition a suffix of (read position .. end) tokens."""
    n, C = len(rows), len(fn_ofs)
    outs = [{k: np.zeros(n) for k in ("first", "rest", "rest_sum")} for _ in range(C)]
    for o in outs:
        o["rest"][[i for i in range(n) if not conts[i]]] = math.nan
    if not n or not C:
        return outs
    fns = [[f(i) for i in range(n)] for f in fn_ofs]
    if not USE_CACHE:
        return _continuation_kl_direct(model, tok, rows, conts, fns, outs, layer=layer, bs=bs)
    classes: dict[tuple[int, ...], list[int]] = {}
    for c in range(C):
        classes.setdefault(tuple(_need(fns[c][i], rows[i]) for i in range(n)), []).append(c)
    for need, cs in classes.items():
        jobs = []
        for i, r in enumerate(rows):
            L = len(conts[i])
            jobs.append(cache.Job(list(r.ids) + list(conts[i]), suffix=need[i] + L, logit_pos=tuple(range(-L - 1, 0))))
        conds = [_job_edits(layer, fns[c], rows, list(range(n)), [len(conts[i]) for i in range(n)]) for c in cs]
        for ch in cache.run(model, jobs, conds, pad_id=_pad_id(tok), prefill_bs=bs):
            if not len(ch.conds):
                continue
            lp0 = ch.clean.double().log_softmax(-1)  # [R, P, V]
            for r, i in enumerate(ch.jobs.tolist()):
                for b, cc in enumerate(ch.conds.tolist()):
                    c = cs[cc]
                    if fns[c][i] is None:
                        continue
                    # one (job, condition) at a time: an fp64 [R, C, P, V] (Chunk.kl) would outgrow the batch the
                    # cache sized for P positions of fp32 logits
                    first, rest, total = _split_kl(_kl_rows(ch.logits[r, b].double().log_softmax(-1), lp0[r]))
                    outs[c]["first"][i], outs[c]["rest"][i], outs[c]["rest_sum"][i] = first, rest, total
    return outs


def _continuation_kl_direct(
    model: Any,
    tok: Any,
    rows: Sequence[Row],
    conts: Sequence[Sequence[int]],
    fns: list[list[EditFn | Scope | None]],
    outs: list[dict[str, np.ndarray]],
    *,
    layer: int,
    bs: int,
) -> list[dict[str, np.ndarray]]:
    """continuation_kl without the prompt cache: whole sequences through hooks.forward, rows batched by reply length
    (one logit_pos per batch), KL against an unedited pass of the same batch."""
    by_len: dict[int, list[int]] = {}
    for i in range(len(rows)):
        by_len.setdefault(len(conts[i]), []).append(i)
    for L, idx in by_len.items():
        pos = torch.arange(-L - 1, 0)
        for c0 in range(0, len(idx), bs):
            at = idx[c0 : c0 + bs]
            ids, mask = hooks.pad_left([list(rows[i].ids) + list(conts[i]) for i in at], _pad_id(tok))
            lp0 = hooks.forward(model, ids, mask, logit_pos=pos).logits.log_softmax(-1)
            for c, per in enumerate(fns):
                edits = []
                for j, i in enumerate(at):
                    for e in _row_edits(layer, per[i], rows[i], L) or []:
                        edits.append(replace(e, rows=torch.tensor([j])))
                if not edits:
                    continue
                lp = hooks.forward(model, ids, mask, logit_pos=pos, edits=edits).logits.log_softmax(-1)
                kl = _kl_rows(lp, lp0)
                for j, i in enumerate(at):
                    if per[i] is not None:
                        outs[c]["first"][i], outs[c]["rest"][i], outs[c]["rest_sum"][i] = _split_kl(kl[j])
    return outs


def swap_kl(
    model: Any,
    tok: Any,
    rows: Sequence[Row],
    alt: Sequence[Row | None],
    conts: Sequence[Sequence[int]],
    *,
    bs: int = 8,
) -> dict[str, np.ndarray]:
    """continuation_kl's numbers for a condition that rewrites the prompt instead of editing it (the prompting arm):
    KL(alt[i] + conts[i] || rows[i] + conts[i]) at the prompt's last position ("first") and over the continuation
    ("rest", "rest_sum"); nan where alt[i] is None. Whole sequences through hooks.forward, by reply length."""
    n = len(rows)
    out = {k: np.full(n, math.nan) for k in ("first", "rest", "rest_sum")}
    by_len: dict[int, list[int]] = {}
    for i in range(n):
        if alt[i] is not None:
            by_len.setdefault(len(conts[i]), []).append(i)
    for L, idx in by_len.items():
        pos = torch.arange(-L - 1, 0)
        for c0 in range(0, len(idx), bs):
            at = idx[c0 : c0 + bs]
            ids0, m0 = hooks.pad_left([list(rows[i].ids) + list(conts[i]) for i in at], _pad_id(tok))
            alts = [(x, conts[i]) for i in at if (x := alt[i]) is not None]  # every one: `idx` holds alt rows only
            ids1, m1 = hooks.pad_left([list(x.ids) + list(c) for x, c in alts], _pad_id(tok))
            lp0 = hooks.forward(model, ids0, m0, logit_pos=pos).logits.log_softmax(-1)
            lp1 = hooks.forward(model, ids1, m1, logit_pos=pos).logits.log_softmax(-1)
            kl = _kl_rows(lp1, lp0)
            for j, i in enumerate(at):
                out["first"][i], out["rest"][i], out["rest_sum"][i] = _split_kl(kl[j])
    return out


def self_test(model: Any, tok: Any, rows: Sequence[Row], layer: int) -> dict[str, Any]:
    """hooks.self_test on the first rows (identity edit bit-identical, injection read back); raises if it fails."""
    ids, mask = hooks.pad_left([r.ids for r in rows[:4]], _pad_id(tok))
    out = hooks.self_test(model, ids, mask, layer)
    if not out["passed"]:
        raise RuntimeError(f"hook self-test failed: {out}")
    return out


def harvest(
    model: Any,
    tok: Any,
    rows: Sequence[Row],
    layers: Sequence[int],
    ros: dict[str, list[Readout]],
    bs: int = 8,
    max_bs: int | None = None,
) -> tuple[dict[int, np.ndarray], dict[str, np.ndarray]]:
    """fp32 block outputs at each row's read position ({layer: [n, d]}) and its unsteered readout values per name, plus
    "<name>_mass" for a multi-label readout (shares such as p_forced and p_end, digits, months): its label mass per
    row (label_mass), from the same forward (it flags rows whose value rests on little probability). layers []: no
    reads (the companion renderings' values, pipeline.build_harvest). max_bs: measure's, for short prompts."""
    names = list(ros)
    first = measure(model, tok, rows, ros=ros[names[0]] if names else None, read_layers=layers, bs=bs, max_bs=max_bs)
    outs = {names[0]: first} if names else {}
    for name in names[1:]:
        outs[name] = measure(model, tok, rows, ros=ros[name], bs=bs, max_bs=max_bs)
    values = {}
    for name, o in outs.items():
        values[name] = o["value"]
        if o.get("mass") is not None and np.isfinite(o["mass"]).any():
            values[f"{name}_mass"] = o["mass"]
    return first["acts"], values


def _keep_lams(kl: Sequence[float], lams: Sequence[float], budgets: Sequence[float]) -> list[float]:
    """The lambdas that bracket each budget on a mean-KL curve, plus one more on each side."""
    keep: set[int] = set()
    for b in budgets:
        _, lo, hi, _ = bracket(list(kl), b)
        lo, hi = max(lo, 0), max(hi, 0)  # unreached: lo = hi = -1
        keep |= set(range(max(0, lo - 1), min(len(lams), hi + 2)))
    return [lams[i] for i in sorted(keep)]


def _calibrate_many(
    model: Any,
    tok: Any,
    rows: Sequence[Row],
    clean: torch.Tensor,
    fn_ats: Sequence[Callable[[float], EditFn]],
    lams: Sequence[float],
    budgets: Sequence[float],
    *,
    layer: int,
    bs: int = 8,
    per_row: Callable[[Any], Callable[[int], Any]] | None = None,
) -> list[list[float]]:
    """calibrate for several edit families at once: every family x lambda in one measure_many. `per_row` (cross-fitted
    edits): an edit -> its edit per calibration row; default the edit itself on every row."""
    fns = [fn_at(lam) for fn_at in fn_ats for lam in lams]
    of = per_row or (lambda f: lambda i: f)
    if USE_CACHE:
        res = measure_many(model, tok, rows, [of(f) for f in fns], layer=layer, kl=True, bs=bs)
        kls = [float(np.mean(r["kl"])) for r in res]
    else:
        kls = [float(np.mean(measure(model, tok, rows, layer=layer, fn_of=of(f), clean=clean, bs=bs)["kl"]))
               for f in fns]  # fmt: skip
    L = len(lams)
    return [_keep_lams(kls[j * L : (j + 1) * L], lams, budgets) for j in range(len(fn_ats))]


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
    full rows' KL differs a little (the smallest two below the grid, the largest two above it). Every lambda runs in
    one measure_many."""
    return _calibrate_many(model, tok, rows, clean, [fn_at], lams, budgets, layer=layer, bs=bs)[0]


@dataclass
class Collateral:
    """Teacher-forced continuations for collateral KL (the damage axis): each set's rows (indices into steer_eval's task
    rows, neutral rows and QA rows) and their unsteered greedy replies (replies). Task rows count the reply's positions
    AFTER the readout token (the readout's own move is the readout-position KL); neutral and QA prompts count every
    position from the edit on (their last prompt token and the reply)."""

    task_idx: list[int]
    task_conts: list[list[int]]
    neutral_idx: list[int] = field(default_factory=list)
    neutral_conts: list[list[int]] = field(default_factory=list)
    qa_idx: list[int] = field(default_factory=list)
    qa_conts: list[list[int]] = field(default_factory=list)

    def head(self, k: int) -> Collateral:
        """The first k rows of each set (the random arm's calibration rows)."""
        return Collateral(self.task_idx[:k], self.task_conts[:k], self.neutral_idx[:k], self.neutral_conts[:k],
                          self.qa_idx[:k], self.qa_conts[:k])  # fmt: skip

    def forwards_per_condition(self) -> dict[str, int]:
        """Rows and suffix tokens one condition costs on top of the readout-position pass (the cost note)."""
        sets = (self.task_conts, self.neutral_conts, self.qa_conts)
        return {"rows": sum(len(c) for c in sets), "tokens": sum(len(x) + 1 for c in sets for x in c)}


def _every_position(r: dict[str, np.ndarray], conts: Sequence[Sequence[int]]) -> np.ndarray:
    """Mean KL over every position from the edit on: (first + rest sum) / (1 + reply length)."""
    return (r["first"] + r["rest_sum"]) / (1 + np.array([len(c) for c in conts], float))


def _collateral(
    model: Any,
    tok: Any,
    rows: Sequence[Row],
    neutral: Sequence[Row],
    qa: Sequence[Row],
    coll: Collateral,
    task_fns: Sequence[Callable[[int], Any]],
    other: Sequence[Any],
    *,
    layer: int,
    bs: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per condition (task_fns[c]: task row index -> edit; other[c]: the neutral / QA edit): (task [n] the mean KL
    over each reply after its readout token, nan off coll.task_idx; neutral [len(neutral_idx)]; QA [len(qa_idx)]: the
    mean over every position from the edit on)."""
    ti = coll.task_idx
    t = continuation_kl(model, tok, [rows[i] for i in ti], coll.task_conts,
                        [lambda j, f=f: f(ti[j]) for f in task_fns], layer=layer, bs=bs)  # fmt: skip

    def plain(idx: list[int], src: Sequence[Row], conts: list[list[int]]) -> list[np.ndarray]:
        if not idx:
            return [np.zeros(0) for _ in other]
        r = continuation_kl(model, tok, [src[j] for j in idx], conts, [lambda j, o=o: o for o in other], layer=layer,
                            bs=bs)  # fmt: skip
        return [_every_position(x, conts) for x in r]

    nn, qq = plain(coll.neutral_idx, neutral, coll.neutral_conts), plain(coll.qa_idx, qa, coll.qa_conts)
    out = []
    for c in range(len(task_fns)):
        ct = np.full(len(rows), math.nan)
        ct[ti] = t[c]["rest"]
        out.append((ct, nn[c], qq[c]))
    return out


def _prompt_collateral(
    model: Any,
    tok: Any,
    rows: Sequence[Row],
    neutral: Sequence[Row],
    coll: Collateral,
    arm_rows: Sequence[Row],
    arm_neutral: Sequence[Row] | None,
    *,
    bs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The prompting arm's collateral KL (swap_kl: its prompt + the row's reply vs the row's own): after the readout
    token on the task rows, every position on the neutral rows carrying the same words (none: nan); QA nan (no QA
    prompt carries the words)."""
    ti = coll.task_idx
    st = swap_kl(model, tok, [rows[i] for i in ti], [arm_rows[i] for i in ti], coll.task_conts, bs=bs)
    ct = np.full(len(rows), math.nan)
    ct[ti] = st["rest"]
    cn = np.full(len(coll.neutral_idx), math.nan)
    if arm_neutral is not None and coll.neutral_idx:
        ni = coll.neutral_idx
        sn = swap_kl(model, tok, [neutral[j] for j in ni], [arm_neutral[j] for j in ni], coll.neutral_conts, bs=bs)
        cn = _every_position(sn, coll.neutral_conts)
    return ct, cn, np.full(len(coll.qa_idx), math.nan)


@dataclass
class Companion:
    """A companion rendering of steer_eval's task rows (pipeline.companion_rows): rows[i] is task row i's record in
    another format (a report, a modulator value, a descriptive readout), the same token prefix up to the shared anchor
    (its read position, read_at) and format-specific text after it; ros[i] its own readout (readouts.for_item "own");
    table: its behaviour table (real unsteered rows per level) for error@k, None: no error@k."""

    rows: Sequence[Row]
    ros: Sequence[Readout]
    table: dict | None = None


# the arms a companion runs besides the unsteered rows (the design's four companion arms, snap as its chosen part or
# both parts, plus the anchor-only variants): the coherent views need the line, its ceiling and the known-bad arms
COMPANION_ARMS = ("affine", "oracle", "snap", "misaimed", "affine@anchor", "oracle@anchor")


def _runs_on(arm: str, arms: Sequence[str]) -> bool:
    """Whether condition `arm` is one of `arms` (snap runs as "snap" or as its PARTS)."""
    return arm in arms or any(arm in parts and a in arms for a, parts in PARTS.items())


def _check_companion_edits(conds: Sequence[Any], n: int) -> None:
    """Refuse an absolute-position edit (Scope.at: the source-token arms) on companion rows: it names a position of the
    task row's prompt, which sits elsewhere in another format's. Every other edit is placed from each row's own read
    position (the anchor; a Scope's `back` counts from it), so the same function lands on the same anchor activation
    in every format."""
    for c in conds:
        for i in range(n):
            f = c.task(i)
            if isinstance(f, Scope) and f.at is not None:
                raise ValueError(f"arm {c.arm!r} edits an absolute position (Scope.at), which a companion row does "
                                 "not share: run it on the task rows only")  # fmt: skip


@dataclass
class PatchEdits:
    """A patch-like arm at one target (steer_eval `patches`; pipeline.patch_arm, pipeline.ablate_arm): its edit per
    task row (`task`) and per companion row (`views` {companion: edits}: each format's own donor or mean, unlike a
    steering arm, whose companion rows take the task row's edit); None = the row has no edit (no donor at this
    target): its numbers read nan. `goal` / `goals` {companion: [n]}: each row's goal in that view, the donor's own
    unsteered readout (twin_patch, set_patch); None: no goal (ablate)."""

    task: Sequence[Any]
    views: dict[str, Sequence[Any]] = field(default_factory=dict)
    goal: np.ndarray | None = None
    goals: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class _Cond:
    """One steering condition of steer_eval: its edit per task row and the edit of the neutral and QA rows; `patch`:
    a patch-like arm's edits (PatchEdits: no neutral, QA or collateral edit, its own companion edits); `share`:
    conditions with one share key run once (a target-independent edit recorded at every target: ablate)."""

    arm: str
    lam: float
    target: float
    task: Callable[[int], Any]
    other: Any
    patch: PatchEdits | None = None
    share: Any = None


def _unique(conds: Sequence[_Cond]) -> tuple[list[_Cond], list[int]]:
    """(the conditions to run, each condition's index among them): conditions sharing a share key run once."""
    runs: list[_Cond] = []
    at: list[int] = []
    seen: dict[Any, int] = {}
    for c in conds:
        key = ("cond", id(c)) if c.share is None else c.share
        if key not in seen:
            seen[key] = len(runs)
            runs.append(c)
        at.append(seen[key])
    return runs, at


def suffix_reads(model: Any, tok: Any, rows: Sequence[Row], layer: int, *, bs: int = 8,
                 max_bs: int | None = None) -> list[torch.Tensor]:  # fmt: skip
    """Each row's block-`layer` output at every position from its read position to the end of its prompt ([m, d], m =
    -read_at, in the model's dtype: a lossless copy of what the block wrote), from unedited whole-prompt forwards (every
    position of one prompt read in its one forward, _measure_direct): a patch arm's donors and the ablation's per-offset
    means (pipeline.patch_arm, pipeline.ablate_arm)."""
    flat = [replace(r, id=f"{r.id}#{q}", read_at=q) for r in rows for q in range(r.read_at, 0)]
    if not flat:
        return []
    got = _measure_direct(model, tok, flat, read_layers=[layer], bs=bs, max_bs=max_bs)["acts"][layer]
    dtype = next(model.parameters()).dtype
    out, a = [], 0
    for r in rows:
        m = -r.read_at
        out.append(torch.from_numpy(np.ascontiguousarray(got[a : a + m])).to(dtype).clone())
        a += m
    return out


def patch_edit(layer: int, donor: torch.Tensor) -> Scope:
    """Replace a row's block-`layer` output at the m positions from its read position to the end of the prompt (span
    m) by a donor's (suffix_reads [m, d], aligned from the anchor: pipeline.patch_pairs checks that the tokens there
    are the same); positions after the prompt (a second-pass readout's appended tokens) are left to the model. Rows
    sharing the object (one donor) are edited in one call, their positions in row-major order, m per row."""
    m = int(donor.shape[0])
    cache: dict[Any, torch.Tensor] = {}

    def fn(x: torch.Tensor) -> torch.Tensor:
        k = x.shape[0] // m
        if k * m != x.shape[0] or x.shape[1:] != donor.shape[1:]:
            raise ValueError(f"patch at layer {layer}: {tuple(x.shape)} edited positions for a donor of {m} positions")
        key = (x.device, x.dtype)
        if key not in cache:
            cache[key] = donor.to(device=x.device, dtype=x.dtype)
        d = cache[key]
        return d.repeat(k, 1) if k > 1 else d.clone()

    return Scope(((layer, fn),), span=m)


def ablate_edit(layer: int, u: np.ndarray, mu: np.ndarray) -> Scope:
    """Mean-ablation of the unit direction u at m = len(mu) positions from the read position: each position's
    u-coordinate set to mu at its offset from the read position (h + (mu_j - h·u) u: nothing off u moves, and the
    coordinate takes a value it has on real rows). Rows sharing the object are edited in one call (row-major, m per
    row)."""
    m = len(mu)
    uu, mm = np.asarray(u, float), np.asarray(mu, float)
    cache: dict[Any, tuple[torch.Tensor, torch.Tensor]] = {}

    def fn(x: torch.Tensor) -> torch.Tensor:
        k = x.shape[0] // m
        if k * m != x.shape[0]:
            raise ValueError(f"ablation at layer {layer}: {x.shape[0]} edited positions, not a multiple of {m}")
        key = (x.device, x.dtype)
        if key not in cache:
            cache[key] = (torch.as_tensor(uu, dtype=x.dtype, device=x.device),
                          torch.as_tensor(mm, dtype=x.dtype, device=x.device))  # fmt: skip
        tu, tm = cache[key]
        return x + (tm.repeat(k) - x @ tu)[:, None] * tu

    return Scope(((layer, fn),), span=m)


def patch_pass(
    model: Any, tok: Any, rows: Sequence[Row], edits: Sequence[Any], *, ros: Sequence[Readout], layer: int, bs: int = 8
) -> dict[str, np.ndarray]:
    """One patch condition over pairs: rows[i] (a source row, repeated for each of its donors) edited by edits[i]
    (patch_edit; None: no edit, its numbers read nan), through measure_many (the prompt cache): value, mass and kl
    (KL(patched || unpatched) at the last prompt position) per pair (the pick's locality gate, pipeline.locality)."""
    if not rows:
        return {k: np.zeros(0) for k in ("value", "mass", "kl")}
    got = measure_many(model, tok, rows, [lambda i: edits[i]], ros=ros, layer=layer, kl=True, bs=bs)[0]
    none = np.array([e is None for e in edits], bool)
    out = {k: np.asarray(got[k], float).copy() for k in ("value", "mass", "kl")}
    for v in out.values():
        v[none] = math.nan
    return out


def reply_reads(
    model: Any, tok: Any, rows: Sequence[Row], layer: int, *, tokens: int, end: Sequence[int], bs: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """The model's own greedy replies to `rows` (replies: up to `tokens` tokens, cut at `end`), each teacher-forced in
    one unedited forward: the block-`layer` output at every reply token's position [N, d] and that position's max
    next-token probability [N] (the output-confidence direction, pipeline.foreign_directions kind "replies")."""
    reps = replies(model, tok, rows, tokens=tokens, end=end, bs=bs)
    acts: list[np.ndarray] = []
    top: list[np.ndarray] = []
    for r, rep in zip(rows, reps, strict=True):
        if not rep:
            continue
        ids, mask = hooks.pad_left([[*r.ids, *rep]], _pad_id(tok))
        pos = torch.arange(-len(rep), 0)[None]
        out = hooks.forward(model, ids, mask, read_layers=[layer], read_pos=pos, logit_pos=pos)
        acts.append(out.acts[layer][0].numpy())
        top.append(out.logits[0].softmax(-1).max(-1).values.double().numpy())
    if not acts:
        return np.zeros((0, d_model(model)), np.float32), np.zeros(0)
    return np.concatenate(acts), np.concatenate(top)


def _split_edit(fn: Any, src: np.ndarray) -> tuple[Callable[[int], Any], Any]:
    """An arm's edit at one (target, lam) as (per task row, for the neutral and QA rows): an EditFn / Scope for
    every row; {row level: edit, "other": edit} (oracle_shift); {"rows": [edit per task row], "other": edit} (the
    source-token arms: each row's own source position)."""
    if isinstance(fn, dict):
        if "rows" in fn:
            per = fn["rows"]
            return (lambda i: per[i]), fn["other"]
        return (lambda i: fn[float(src[i])]), fn["other"]
    return (lambda i: fn), fn


def crossed(edits: Sequence[Any], fold: np.ndarray, src: np.ndarray) -> Any:
    """Two-fold cross-fitting: one edit per fold (each an EditFn / Scope or a dict of _split_edit's forms) as one
    per-row edit {"rows": [...], "other": ...}: task row i takes fold[i]'s edit, the neutral and QA rows (no base to
    leave out) fold 0's. One fold: that fold's edit, unchanged."""
    if len(edits) == 1:
        return edits[0]
    parts = [_split_edit(e, src) for e in edits]
    return {"rows": [parts[int(k)][0](i) for i, k in enumerate(fold)], "other": parts[0][1]}


def steer_eval(
    model: Any,
    tok: Any,
    *,
    layer: int,
    fit: steer.Fit | Sequence[steer.Fit],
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
    random_lams: Sequence[float] = (),
    budgets: Sequence[float] = (),
    anchor_targets: Sequence[float] = (),
    calib_rows: int = 16,
    axis: str = "task",
    qa: Sequence[Row] = (),
    qa_gold: Sequence[set[int]] = (),
    collateral: Collateral | None = None,
    seed: int = 0,
    bs: int = 8,
    fold: np.ndarray | None = None,
    random_pc_dirs: int = 0,
    plain_bs: int | None = None,
    companions: dict[str, Companion] | None = None,
    companion_arms: Sequence[str] = COMPANION_ARMS,
    patches: dict[str, dict[float | None, PatchEdits]] | None = None,
    foreign: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Every arm x lambda x target level on the same rows through the same hook, layer and positions. Returns arrays
    over conditions C (arm, lam, target) and rows n: value [C, n], error [C, n], kl_task [C, n], kl_neutral [C, m] (m
    neutral rows), acc_qa [C, k] (top-1 correct on k held-out QA rows, edited at their last token like the neutral rows;
    nan for prompting), plus the rows' own level, template and id. "unsteered" is lam 0 at each target; the LAMBDA_ARMS
    are steer.arm_fn ("snap" runs as the neighbour `snap` names per target, chosen on dev rows by the pick, else as both
    PARTS snap_lo and snap_hi); `extra` arms are (target, lam) -> an edit (EditFn or Scope) or a dict {row level: edit,
    "other": edit for the neutral and QA rows} or {"rows": [edit per row], "other": edit} (pipeline.extra_arms: oracle,
    oracle_shift, curve_shuffled, the scope and source variants). "random" runs as random_0 .. random_{random_dirs - 1}
    (seeds seed + k; analysis takes the median direction), each direction at each target only at the lambdas `calibrate`
    keeps for `budgets` plus the anchor (the prompting arm's mean KL on the `axis` rows at `anchor_targets`) on
    `calib_rows` rows of the `axis` (every lambda when no budget is given); its grid is `lams` plus `random_lams`
    (pipeline: past 1, so a direction can reach the top budget). "random_pc" in `arms` runs the same way as random_pc_0
    .. random_pc_{random_pc_dirs - 1} (steer.arm_fn "random_pc": a random direction in the top activation PCs, u
    projected out; seeds seed + RANDOM_PC_SEED + k), calibrated to the same budgets and anchor, so analysis reads it at
    affine's KL (KL-matched).
    Every steering condition is planned first, then the task, neutral and QA rows each run all of them in one
    measure_many (the prompt cache); the unsteered rows and the prompting arm's own prompts run whole.
    With `collateral` (the damage axis) every condition also gets kl_coll_task [C, n] (nan off its task rows),
    kl_coll_neutral and kl_coll_qa: per-token KL over teacher-forced unsteered replies (continuation_kl; the prompting
    arm: swap_kl, nan on QA); analysis reads them as the "collateral" axis (collateral_axis), and the random directions
    keep the lambdas bracketing the budgets and the prompting arm's collateral KL too. `fit` may be one fit per fold
    with `fold` [n] naming each task row's fold (two-fold cross-fitting by base: row i is edited by the fit that left
    its base out; crossed), the neutral and QA rows by fold 0's; `extra` arms come crossed.
    `companions` {name k: Companion} (the coherent views, contract C2): companion row i takes task row i's own edit
    c.task(i) under every condition of `companion_arms` (COMPANION_ARMS; the pick: affine and curve), placed from its
    own read position (the anchor every format shares, so the edit acts on the same activation) through one more
    measure_many per companion: value@k and mass@k [C, n] (label_mass), error@k [C, n] against its table, nan for the
    other conditions (prompting rows exist only for the task's own format, random and the rest are not run), the
    unsteered conditions its whole-prompt clean pass, also value0@k [n]; "companions" lists the names. No KL is read
    on companion rows: every view keeps the task rows' KL, units and source levels.
    `patches` {arm: {target: PatchEdits}} (patch-like arms: twin_patch / set_patch, the full-residual patch from a
    donor row; ablate, the mean-ablation of u): one condition (arm, lam 1, target) per target the arm has, its own
    edit per task row and per companion row (PatchEdits.views: each format's own donor, so its companion views run
    whatever companion_arms says), rows without an edit nan; target key None: one edit for every target, run once and
    recorded at each; no edit of the neutral, QA or collateral rows (kl_neutral, acc_qa, kl_coll_* nan), the task
    rows' KL as usual; "patch_goal" [C, n] (and patch_goal@k) each patch condition's goal per row (the donor's own
    unsteered readout), nan elsewhere. `foreign` {name: unit direction} (foreign-direction controls: numeral,
    outconf): each runs as an arm of that name, the line's schedule along the direction (as random's, every fold's
    own reference and step), calibrated like random to the budgets and the anchor and also to bracket the line's
    (affine's) mean KL at lambda 1 per target on the calibration rows (matched damage); on the companions iff its
    name is in companion_arms."""
    n = len(rows)
    fits = [fit] if isinstance(fit, steer.Fit) else list(fit)
    if len(fits) > 1 and (fold is None or len(fold) != n):
        raise ValueError(f"{len(fits)} fits need a fold per row ({n} rows)")
    clean = measure(model, tok, rows, ros=ros, keep=True, bs=bs, max_bs=plain_bs)
    clean_n = measure(model, tok, neutral, keep=True, bs=bs, max_bs=plain_bs)["lp"]
    src = levels_of(rows)
    extra = extra or {}

    def arm_edit(a: str, h: float, lam: float, rng: int) -> Any:  # one fit, or every fold's crossed
        return crossed([steer.arm_fn(f, a, h, lam, rng=rng) for f in fits], np.asarray(fold), src)

    def correct(top1: np.ndarray) -> np.ndarray:
        return np.array([float(int(top1[i]) in qa_gold[i]) for i in range(len(qa))])

    acc0 = (
        correct(measure(model, tok, qa, keep=True, bs=bs, max_bs=plain_bs)["lp"].argmax(-1).numpy())
        if qa
        else np.zeros(0)
    )
    zeros_n, zeros_m = np.zeros(n), np.zeros(len(neutral))
    plan: list[
        _Cond | tuple
    ] = []  # in output order: steering conditions, or finished (arm, lam, h, value, kl, kl_n, acc)

    def lam_arm(name: str, fn_at: Callable[[float], Any], h: float) -> None:
        for lam in lams:
            task, other = _split_edit(fn_at(lam), src)
            plan.append(_Cond(name, lam, h, task, other))

    prompt_kl: dict[float, float] = {}
    prompt_coll: dict[float, float] = {}
    no_coll = None
    if collateral is not None:
        ct0 = np.full(n, math.nan)
        ct0[collateral.task_idx] = 0.0
        no_coll = (ct0, np.zeros(len(collateral.neutral_idx)), np.zeros(len(collateral.qa_idx)))
    for h in targets:
        plan.append(("unsteered", 0.0, h, clean["value"], zeros_n, zeros_m, acc0, no_coll))
        for arm in arms:
            if arm in extra:
                lam_arm(arm, lambda lam, f=extra[arm], h=h: f(h, lam), h)
            elif arm in LAMBDA_ARMS and arm != "random":
                chosen = (snap or {}).get(h) if arm == "snap" else None  # the dev rows' neighbour, run as "snap"
                for part in [chosen] if chosen else PARTS.get(arm, (arm,)):
                    lam_arm(arm if chosen else part, lambda lam, a=part, h=h: arm_edit(a, h, lam, seed), h)
            elif arm == "prompting" and prompt_rows is not None and h in prompt_rows:
                p = measure(model, tok, prompt_rows[h], ros=ros, clean=clean["lp"], bs=bs, max_bs=plain_bs)
                kn = np.full(len(neutral), math.nan)  # no neutral rows carry this prompt: its KL there is unknown
                if neutral_prompt_rows is not None and h in neutral_prompt_rows:
                    kn = measure(model, tok, neutral_prompt_rows[h], clean=clean_n, bs=bs, max_bs=plain_bs)["kl"]
                kl_axis = kn if axis == "neutral" else p["kl"]
                if np.isfinite(kl_axis).any():
                    prompt_kl[h] = float(np.nanmean(kl_axis))
                coll = None
                if collateral is not None:
                    coll = _prompt_collateral(model, tok, rows, neutral, collateral, prompt_rows[h],
                                              (neutral_prompt_rows or {}).get(h), bs=bs)  # fmt: skip
                    prompt_coll[h] = collateral_axis(coll)
                plan.append((arm, math.nan, h, p["value"], p["kl"], kn, np.full(len(qa), math.nan), coll))
        for name, by_t in (patches or {}).items():  # patch-like arms: one condition per target (no lambda)
            fixed = float(h) not in by_t  # the None key's edit: the same at every target, run once
            pe = by_t.get(None) if fixed else by_t[float(h)]
            if pe is not None:
                plan.append(_Cond(name, 1.0, float(h), (lambda i, e=pe.task: e[i]), None, patch=pe,
                                  share=("fixed", name) if fixed else None))  # fmt: skip
    families = [(a, nd) for a, nd in (("random", random_dirs), (steer.RANDOM_PC, random_pc_dirs)) if a in arms and nd]
    fdirs = dict(foreign or {})
    clash = sorted(set(fdirs) & {*arms, *LAMBDA_ARMS, *PARTS, *extra, *(patches or {}), "unsteered", "prompting"})
    if clash:
        raise ValueError(f"foreign arms {clash} reuse the name of another arm")
    if families or fdirs:  # random, random_pc and the foreign directions: each calibrated alike
        anchor = [prompt_kl[h] for h in anchor_targets if h in prompt_kl]
        goal = [*budgets, *([float(np.mean(anchor))] if anchor else [])]
        cal = np.unique(np.linspace(0, (len(neutral) if axis == "neutral" else n) - 1, calib_rows).astype(int))
        cal_rows = [(neutral if axis == "neutral" else rows)[i] for i in cal]
        cal_clean = (clean_n if axis == "neutral" else clean["lp"])[torch.as_tensor(cal)]
        r_lams = sorted({*lams, *random_lams})
        coll_anchor = [prompt_coll[h] for h in anchor_targets if h in prompt_coll and math.isfinite(prompt_coll[h])]
        goal_c = [*budgets, *([float(np.mean(coll_anchor))] if coll_anchor else [])]

        def at_cal(f: Any) -> Callable[[int], Any]:  # a (crossed) edit on the calibration rows
            task, other = _split_edit(f, src)
            return (lambda i: other) if axis == "neutral" else (lambda i: task(int(cal[i])))

        def kept(fn_ats: list[Callable[[float], Any]], goal_: list[float]) -> list[list[float]]:
            """The lambdas of r_lams each family keeps: bracketing `goal_` on the KL axis and goal_c on collateral."""
            uses = (
                _calibrate_many(model, tok, cal_rows, cal_clean, fn_ats, r_lams, goal_, layer=layer, bs=bs,
                                per_row=at_cal)
                if goal_
                else [r_lams] * len(fn_ats)
            )  # fmt: skip
            if collateral is not None and goal_c:  # keep the lambdas bracketing the budgets on the collateral axis too
                fns = [f(lam) for f in fn_ats for lam in r_lams]
                parts = [_split_edit(f, src) for f in fns]
                cr = _collateral(model, tok, rows, neutral, qa, collateral.head(calib_rows), [t for t, _ in parts],
                                 [o for _, o in parts], layer=layer, bs=bs)  # fmt: skip
                kls_c, L = [collateral_axis(x) for x in cr], len(r_lams)
                uses = [
                    sorted({*use, *_keep_lams(kls_c[j * L : (j + 1) * L], r_lams, goal_c)})
                    for j, use in enumerate(uses)
                ]
            return uses

        if families:
            hk = [(a, h, k) for a, nd in families for h in targets for k in range(nd)]

            def fn_at(a: str, h: float, k: int) -> Callable[[float], Any]:
                return lambda lam: arm_edit(a, h, lam, seed + k + (RANDOM_PC_SEED if a == steer.RANDOM_PC else 0))

            for (a, h, k), use in zip(hk, kept([fn_at(*x) for x in hk], goal), strict=True):
                for lam in use:
                    plan.append(_Cond(f"{a}_{k}", lam, h, *_split_edit(fn_at(a, h, k)(lam), src)))
        if fdirs:  # the line's schedule along another direction; lambdas also bracketing the line's KL at lambda 1
            line = measure_many(model, tok, cal_rows, [at_cal(arm_edit("affine", h, 1.0, seed)) for h in targets],
                                layer=layer, kl=True, bs=bs)  # fmt: skip
            for h, lk in zip(targets, line, strict=True):
                ats = [_along(fits, np.asarray(v, float), h, fold, src) for v in fdirs.values()]
                for name, at, use in zip(fdirs, ats, kept(ats, [*goal, float(np.mean(lk["kl"]))]), strict=True):
                    for lam in use:
                        plan.append(_Cond(name, lam, h, *_split_edit(at(lam), src)))
    conds = [c for c in plan if isinstance(c, _Cond)]
    runs, at_run = _unique(conds)  # a shared (target-independent) edit runs once
    ran = measure_many(model, tok, rows, [c.task for c in runs], ros=ros, layer=layer, kl=True, bs=bs)
    task = [ran[a] for a in at_run]
    steer_c = [c for c in conds if c.patch is None]  # patch-like arms edit neither neutral, QA nor collateral rows
    other = [lambda i, o=c.other: o for c in steer_c]
    neut = measure_many(model, tok, neutral, other, layer=layer, kl=True, bs=bs)
    qa_r = measure_many(model, tok, qa, other, layer=layer, bs=bs) if qa else []
    coll_r = (
        _collateral(model, tok, rows, neutral, qa, collateral, [c.task for c in steer_c], [c.other for c in steer_c],
                    layer=layer, bs=bs)
        if collateral is not None
        else []
    )  # fmt: skip
    out: dict[str, list] = {
        k: [] for k in ("arm", "lam", "target", "value", "error", "kl_task", "kl_neutral", "acc_qa")
    }
    colls: list[Any] = []
    j = js = 0
    for c in plan:
        if isinstance(c, _Cond):
            t = task[j]
            j += 1
            if c.patch is None:
                acc = correct(qa_r[js]["top1"]) if qa else np.zeros(0)
                rec = (c.arm, c.lam, c.target, t["value"], t["kl"], neut[js]["kl"], acc, coll_r[js] if coll_r else None)
                js += 1
            else:  # rows without an edit (no donor) read nan; no neutral, QA or collateral numbers
                none = np.array([c.task(i) is None for i in range(n)], bool)
                value, kl_t = np.asarray(t["value"], float).copy(), np.asarray(t["kl"], float).copy()
                value[none], kl_t[none] = math.nan, math.nan
                nan_coll = None if collateral is None else (np.full(n, math.nan), np.full(len(collateral.neutral_idx),
                                                            math.nan), np.full(len(collateral.qa_idx), math.nan))  # fmt: skip
                rec = (c.arm, c.lam, c.target, value, kl_t, np.full(len(neutral), math.nan), np.full(len(qa), math.nan),
                       nan_coll)  # fmt: skip
        else:
            rec = c
        arm, lam, h, value, kl_task, kl_n, acc, coll = rec
        err = readouts.target_error(value, np.full(n, h), table, by, period=period)
        for k, v in zip(out, (arm, lam, h, value, err, kl_task, kl_n, acc), strict=True):
            out[k].append(v)
        colls.append(coll)
    res: dict[str, Any] = {k: np.array(v) for k, v in out.items()}
    if collateral is not None:
        for s_, name in enumerate(COLLATERAL_SETS):
            res[f"kl_coll_{name}"] = np.array([x[s_] for x in colls])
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
    if patches:  # each patch condition's goal per row (the donor's own readout), nan elsewhere
        res["patch_goal"] = _patch_goals(plan, n, None)
    if companions:
        res.update(_companion_views(model, tok, plan, companions, companion_arms, n=n, layer=layer, by=by,
                                    period=period, bs=bs, plain_bs=plain_bs))  # fmt: skip
    return res


def _along(fits: Sequence[steer.Fit], v: np.ndarray, h: float, fold: np.ndarray | None, src: np.ndarray) -> Any:
    """A foreign direction's edit family toward h, lambda -> edit: the line's schedule along the unit direction v (each
    fold's reference and calibrated step, as the random arm: project_fn(v, ref·v + ref_step(h), lambda)), crossed over
    the folds."""

    def at(lam: float) -> Any:
        fns = [steer.project_fn(v, float(f.ref @ v) + steer.ref_step(f, h), lam) for f in fits]
        return crossed(fns, np.asarray(fold), src)

    return at


def _patch_goals(plan: Sequence[Any], n: int, k: str | None) -> np.ndarray:
    """[C, n] each patch condition's goal in view k (None: the task rows'), nan for every other condition."""
    out = np.full((len(plan), n), math.nan)
    for j, c in enumerate(plan):
        if isinstance(c, _Cond) and c.patch is not None:
            g = c.patch.goal if k is None else c.patch.goals.get(k)
            if g is not None:
                out[j] = np.asarray(g, float)
    return out


def _companion_views(
    model: Any,
    tok: Any,
    plan: Sequence[Any],
    companions: dict[str, Companion],
    arms: Sequence[str],
    *,
    n: int,
    layer: int,
    by: np.ndarray | None,
    period: float | None,
    bs: int,
    plain_bs: int | None,
) -> dict[str, Any]:
    """steer_eval's companion arrays (its docstring): per companion one whole-prompt clean pass and one measure_many
    over the conditions of `arms`, each companion row edited by its task row's own edit."""
    conds = [c for c in plan if isinstance(c, _Cond) and (c.patch is not None or _runs_on(c.arm, arms))]
    _check_companion_edits([c for c in conds if c.patch is None], n)
    out: dict[str, Any] = {"companions": np.array(list(companions))}
    C = len(plan)
    for k, comp in companions.items():
        if len(comp.rows) != n or len(comp.ros) != n:
            raise ValueError(f"companion {k!r}: {len(comp.rows)} rows / {len(comp.ros)} readouts for {n} task rows")
        clean = measure(model, tok, comp.rows, ros=comp.ros, bs=bs, max_bs=plain_bs)
        mine = [c for c in conds if c.patch is None or k in c.patch.views]  # a patch arm: its own edits per format
        runs, at_run = _unique(mine)
        edits = [c.task if c.patch is None else (lambda i, e=c.patch.views[k]: e[i]) for c in runs]
        ran = measure_many(model, tok, comp.rows, edits, ros=comp.ros, layer=layer, bs=bs)
        by_cond = {id(c): ran[a] for c, a in zip(mine, at_run, strict=True)}
        value, mass = np.full((C, n), math.nan), np.full((C, n), math.nan)
        error = np.full((C, n), math.nan)
        for j, c in enumerate(plan):
            if isinstance(c, _Cond):
                if id(c) not in by_cond:
                    continue
                v, m, h = by_cond[id(c)]["value"], by_cond[id(c)]["mass"], c.target
                if c.patch is not None:  # rows without a donor in this format read nan
                    none = np.array([e is None for e in c.patch.views[k]], bool)
                    v, m = np.where(none, math.nan, v), np.where(none, math.nan, m)
            elif c[0] == "unsteered":
                v, m, h = clean["value"], clean["mass"], c[2]
            else:  # the prompting arm: its rows are the task's own format only
                continue
            value[j], mass[j] = v, m
            if comp.table is not None:
                error[j] = readouts.target_error(v, np.full(n, h), comp.table, by, period=period)
        out.update({f"value@{k}": value, f"mass@{k}": mass, f"value0@{k}": clean["value"]})
        if comp.table is not None:
            out[f"error@{k}"] = error
        if any(c.patch is not None for c in conds):
            out[f"patch_goal@{k}"] = _patch_goals(plan, n, k)
    return out


def patching(
    model: Any,
    tok: Any,
    *,
    layer: int,
    fit: steer.Fit | Sequence[steer.Fit],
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
    nec_rows: Sequence[Row] = (),
    nec_ros: Sequence[Readout] = (),
    nec_by: np.ndarray | None = None,
    nec_clusters: np.ndarray | None = None,
    nec_strata: np.ndarray | None = None,
    fold: np.ndarray | None = None,
    nec_fold: np.ndarray | None = None,
    metric: str = "row",
    goal: np.ndarray | None = None,
    levels: np.ndarray | None = None,
) -> dict[str, Any]:
    """Is the off-line part the reason (Method tab, measurement 3)? Sufficiency, on every row and target: the
    one-direction edit to the target (affine, lam 1) plus a swap of the off-line coordinates (steer.offline_basis) to
    those of the real target-level mean (target_acts), against the one-direction edit alone; effect = error(affine) -
    error(affine + swap), positive = the off-line part moves behaviour toward the target beyond what the line does.
    Control: the same affine edit plus a step of the same size per row along a random direction off the curve's and the
    centroids' span (steer.matched_fn, n_random seeds), inside and outside the top activation PCs (and inside the top
    PC_NULL_K only, "inside_pc8", descriptive: PATCH_NULLS). Necessity (descriptive, never gating), on `nec_rows`: real
    prompts AT the held-out levels (test items), each scored against its own level's behaviour: the off-line coordinates
    set to the training mean, effect = error after - before (does behaviour drift away?), against the same norm-matched
    random steps; none given: skipped. beyond_random (the gating test): both sufficiency offline-minus-random lower 95%
    bounds exceed `floor` (readout units; params.patch_floor), never merely 0. CIs: bootstrap over `clusters` (default
    the rows' templates) within `strata`, small-G t check (mean_ci). "line" = unsteered error minus affine's (context).
    `fit` may be one fit per fold with `fold` [rows] naming each row's (two-fold cross-fitting by base): each row's
    line, off-line basis and random directions come from its fold's fit. So do the necessity rows', by `nec_fold`
    [nec_rows] (None: fold 0's fit for every one); the caller gives each fold only held-out rows of bases outside that
    fold's fit (pipeline.necessity_rows). Sufficiency (and beyond_random) is scored by the run's headline `metric`
    (analysis.headline): "twin" = per row |readout - its twin's unsteered readout at the target| (`goal` [targets,
    rows], the confirm's twin readouts), "bias" = the population bias |mean(readout - b*)| per (target, source level)
    cell, averaged over the cells (_bias_sufficiency: differences of that statistic, cluster bootstrap; `levels` [rows]
    the rows' source levels, default each row's .level), "row" (exp01) = the per-row |readout - mean
    real readout at the target|; with another metric the per-row one is reported beside it as "sufficiency_row"
    (secondary, never gating). Necessity stays on the per-row metric (descriptive)."""
    if metric not in ("row", "twin", "bias"):
        raise ValueError(f"metric must be 'row', 'twin' or 'bias', got {metric!r}")
    if metric == "twin" and (goal is None or np.shape(goal) != (len(targets), len(rows))):
        raise ValueError("metric 'twin' needs goal [targets, rows]: each row's twin readout at each target")
    fits = [fit] if isinstance(fit, steer.Fit) else list(fit)
    fk = np.zeros(len(rows), int) if fold is None else np.asarray(fold, int)
    offs = [steer.offline_basis(f) for f in fits]
    off = offs[0]
    if len(off) == 0:
        return {"skipped": "the curve's span has no off-line direction (k = 1)", "floor": floor, "beyond_random": False}
    tmpl = np.array([r.template for r in rows]) if clusters is None else np.asarray(clusters)
    v0 = measure(model, tok, rows, ros=ros, bs=bs)["value"]
    dirs: dict[str, list[list[np.ndarray]]] = {}  # where -> per fold, the n_random directions
    for where in PATCH_NULLS:
        try:
            dirs[where] = [[steer.random_direction(f, seed + 1 + s, where) for s in range(n_random)] for f in fits]
        except ValueError:  # no room for a random direction there (tiny d)
            dirs[where] = [[] for _ in fits]
    # every edit of the test first (one measure_many: each row's prompt runs once), then the same arithmetic; an edit
    # is one EditFn per fold, row i taking its fold's
    plan: list[list[EditFn]] = []
    for h in targets:
        t = np.asarray(target_acts[h], float)
        line = [steer.arm_fn(f, "affine", h, 1.0) for f in fits]
        plan += [line, [steer.compose(x, steer.span_fn(o, t, 1.0)) for x, o in zip(line, offs, strict=True)]]
        plan += [[steer.compose(line[k], steer.matched_fn(offs[k], t, dirs[w][k][j])) for k in range(len(fits))]
                 for w in PATCH_NULLS for j in range(len(dirs[w][0]))]  # fmt: skip
    done = measure_many(model, tok, rows, [lambda i, fs=fs: fs[fk[i]] for fs in plan], ros=ros, layer=layer, bs=bs)
    values = iter([r["value"] for r in done])

    def run() -> np.ndarray:
        """The next planned edit's values (planned in exactly this call order)."""
        return next(values)

    # the planned edits' readouts per target, in plan order: the line, the line + swap, the random steps per null
    got: list[dict[str, Any]] = []
    for _ in targets:
        got.append({"line": run(), "swap": run(), **{w: [run() for _ in dirs[w][0]] for w in PATCH_NULLS}})
    assert next(values, None) is None, "patching used fewer edits than it planned"

    def per_row(e: Callable[[np.ndarray, int], np.ndarray]) -> dict[str, np.ndarray]:
        """Per (target, row) sufficiency terms under a per-row error e(values, target index)."""
        suff: dict[str, list[np.ndarray]] = {"line": [], "offline": [], **{f"random_{w}": [] for w in PATCH_NULLS}}
        for k, g in enumerate(got):
            e_line = e(g["line"], k)
            suff["line"].append(e(v0, k) - e_line)
            suff["offline"].append(e_line - e(g["swap"], k))
            for where in PATCH_NULLS:
                rnd = np.mean([e(v, k) for v in g[where]], 0) if g[where] else np.full(len(rows), math.nan)
                suff[f"random_{where}"].append(e_line - rnd)
        return {k: np.concatenate(v) for k, v in suff.items()}

    T = len(targets)
    lvs = [np.full(len(rows), h) for h in targets]
    nk = np.zeros(len(nec_rows), int) if nec_fold is None else np.asarray(nec_fold, int)
    nec = _necessity(model, tok, layer, offs, [f.mean for f in fits], dirs, nec_rows, nec_ros, table, nec_by, period,
                     bs, nk)  # fmt: skip
    st = None if strata is None else np.asarray(strata)
    cl_s, st_s = np.tile(tmpl, T), None if st is None else np.tile(st, T)
    out: dict[str, Any] = {
        "dim": len(off),
        "n_random": n_random,
        "n_rows": len(rows),
        "floor": floor,
        "metric": metric,
        "control": "norm-matched random directions off the span",
        "sufficiency": {"role": "gating (beyond_random)", "metric": PATCH_METRIC[metric]},
        "necessity": {"role": "descriptive", "rows": "held-out-level test rows (real target prompts) of bases outside "
                      "their fold's fit, each edited by that fold's fit", "n_rows": len(nec_rows),
                      "n_rows_per_fold": np.bincount(nk, minlength=len(fits)).tolist(), "metric": PATCH_METRIC["row"]}
        if nec else {"role": "descriptive", "skipped": "no held-out-level rows"},
    }  # fmt: skip

    def row_error(v: np.ndarray, k: int) -> np.ndarray:  # the per-row metric
        return readouts.target_error(v, lvs[k], table, by, period=period)

    def wrap(d: np.ndarray) -> np.ndarray:
        d = np.asarray(d, float)
        return d if period is None else (d + period / 2) % period - period / 2

    twin = np.asarray(goal, float) if goal is not None else np.full((T, len(rows)), math.nan)

    def twin_error(v: np.ndarray, k: int) -> np.ndarray:  # the headline twin metric
        return np.abs(wrap(v - twin[k]))

    groups: list[tuple[str, dict[str, np.ndarray], np.ndarray, np.ndarray | None]] = []
    if metric == "bias":
        bstar = [target_values(table, lv, by) for lv in lvs]
        dev = [{"s0": wrap(v0 - b), **{k: wrap(g[k] - b) for k in ("line", "swap")},
                **{w: [wrap(v - b) for v in g[w]] for w in PATCH_NULLS}} for g, b in zip(got, bstar, strict=True)]  # fmt: skip
        src = (np.asarray(levels, float) if levels is not None else
               np.array([float(getattr(r, "level", math.nan)) for r in rows]))  # fmt: skip
        out["sufficiency"].update(_bias_sufficiency(dev, cl_s, st_s, n_boot=n_boot, seed=seed, sources=src))
    else:
        groups.append(("sufficiency", per_row(row_error if metric == "row" else twin_error), cl_s, st_s))
    if metric != "row":  # the per-row metric beside the headline, never gating
        out["sufficiency_row"] = {"role": "secondary: never gating", "metric": PATCH_METRIC["row"]}
        groups.append(("sufficiency_row", per_row(row_error), cl_s, st_s))
    ntmpl = np.array([r.template for r in nec_rows]) if nec_clusters is None else np.asarray(nec_clusters)
    if nec:
        groups.append(("necessity", nec, ntmpl, None if nec_strata is None else np.asarray(nec_strata)))
    for kind, d, cl, sa in groups:
        for name, v in d.items():
            out[kind][name] = mean_ci(v, cl, strata=sa, n_boot=n_boot, seed=seed)
        for where in PATCH_NULLS:
            if f"random_{where}" not in d:  # necessity: the gating nulls only
                continue
            diff = d["offline"] - d[f"random_{where}"]
            if np.isfinite(diff).sum() >= 2:
                out[kind][f"offline_minus_random_{where}"] = mean_ci(diff, cl, strata=sa, n_boot=n_boot, seed=seed)
    out["descriptive_nulls"] = {w: "review 9: random steps in the top PC_NULL_K activation PCs (the random_pc arm's "
                                "space) off the span; reported, never in beyond_random" for w in PATCH_NULLS[2:]}  # fmt: skip
    for kind in ("sufficiency", "sufficiency_row"):
        if kind not in out:
            continue
        diffs = [out[kind].get(f"offline_minus_random_{w}") for w in PATCH_NULLS[:2]]
        passed = all(d is not None and d["lo"] is not None and d["lo"] > floor for d in diffs)
        if kind == "sufficiency":
            out["beyond_random"] = passed  # the gate: the headline metric's, the gating nulls only
        else:
            out[kind]["beyond_random"] = passed  # the per-row metric's, reported only
    return out


# what the patch test's sufficiency is scored by (patching's metric)
PATCH_METRIC = {
    "row": "per row |readout - mean real readout at the target| (the pre-review-6 metric)",
    "twin": "per row |readout - its twin's unsteered readout at the target| (the headline twin metric)",
    "bias": "population bias |mean(readout - b*)| per target, differences bootstrapped as that statistic",
}


def _bias_sufficiency(
    dev: list[dict[str, Any]],
    clusters: np.ndarray,
    strata: np.ndarray | None,
    *,
    n_boot: int,
    seed: int,
    sources: np.ndarray | None = None,
) -> dict[str, Any]:
    """patching's sufficiency under the population-bias metric. `dev`: per target, each edit's per-row signed
    deviation from b* (s0 unsteered, line, swap, the random steps per null, PATCH_NULLS); `sources` [rows]: each row's
    source level (None or nan: one cell per target). B(x) = |mean over rows of x| in a (target, source level) cell (per
    cell, as analysis.score: rows from below and above a target would cancel in one pooled mean). Statistics, each the
    mean over the cells: line = B(s0) - B(line); offline = B(line) - B(swap);
    random_<null> = B(line) - mean over directions of B(random); offline_minus_random_<null> = mean B(random) -
    B(swap); one cluster bootstrap (clusters within strata) for all of them (paired draws), percentile 95%
    intervals."""
    J = {w: len(dev[0][w]) for w in PATCH_NULLS}
    cols = [np.concatenate([d["s0"] for d in dev]), np.concatenate([d["line"] for d in dev]),
            np.concatenate([d["swap"] for d in dev])]  # fmt: skip
    cols += [np.concatenate([d[w][j] for d in dev]) for w in PATCH_NULLS for j in range(J[w])]
    n = len(dev[0]["s0"])
    src = np.zeros(n) if sources is None else np.where(np.isnan(np.asarray(sources, float)), -np.inf, sources)
    cell = np.unique(np.stack([np.repeat(np.arange(len(dev)), n), np.tile(src, len(dev))], 1), axis=0,
                     return_inverse=True)[1].ravel()  # fmt: skip
    rows = np.stack([*cols, cell], 1)
    names = ["line", "offline", *[f"random_{w}" for w in PATCH_NULLS],
             *[f"offline_minus_random_{w}" for w in PATCH_NULLS]]  # fmt: skip

    def bias(x: np.ndarray) -> float:
        x = x[np.isfinite(x)]
        return abs(float(x.mean())) if len(x) else math.nan

    def stat(a: np.ndarray) -> np.ndarray:
        per = []
        for t in np.unique(a[:, -1]):
            s = a[a[:, -1] == t]
            b0, bl, bs = bias(s[:, 0]), bias(s[:, 1]), bias(s[:, 2])
            rnd, k = {}, 3
            for w in PATCH_NULLS:
                rnd[w] = float(np.mean([bias(s[:, k + j]) for j in range(J[w])])) if J[w] else math.nan
                k += J[w]
            per.append([b0 - bl, bl - bs, *[bl - rnd[w] for w in PATCH_NULLS], *[rnd[w] - bs for w in PATCH_NULLS]])
        return np.mean(np.asarray(per, float), 0)

    est = stat(rows)
    draws = stats.cluster_bootstrap(rows, clusters, stat, n_boot, seed, strata=strata)
    g = len(np.unique(clusters))
    out: dict[str, Any] = {}
    for i, name in enumerate(names):
        d = draws[:, i][np.isfinite(draws[:, i])]
        if not math.isfinite(est[i]) or len(d) < 2:
            continue
        lo, hi = (float(x) for x in np.quantile(d, [0.025, 0.975]))
        out[name] = {"mean": float(est[i]), "lo": lo, "hi": hi, "n": len(rows), "n_clusters": g, "level": 0.95,
                     "method": "bootstrap (population bias)"}  # fmt: skip
    return out


def _necessity(
    model: Any,
    tok: Any,
    layer: int,
    offs: Sequence[np.ndarray],
    means: Sequence[np.ndarray],
    dirs: dict[str, list[list[np.ndarray]]],
    rows: Sequence[Row],
    ros: Sequence[Readout],
    table: dict,
    by: np.ndarray | None,
    period: float | None,
    bs: int,
    fold: np.ndarray,
) -> dict[str, np.ndarray]:
    """patching's necessity on `rows` (real prompts at the held-out levels): per row, error at its own level after
    the off-line coordinates are set to the training mean (and after norm-matched random steps, averaged per side)
    minus the error before; each row's off-line basis, mean and random directions from its fold's fit (fold [rows],
    per fold offs / means / dirs[where]); {} without rows."""
    if not rows:
        return {}
    lv = levels_of(rows)
    plans = [[steer.span_fn(o, m, 1.0)] + [steer.matched_fn(o, m, d) for w in ("inside", "outside") for d in dirs[w][j]]
             for j, (o, m) in enumerate(zip(offs, means, strict=True))]  # fmt: skip
    fn_ofs = [lambda i: None, *[lambda i, j=j: plans[fold[i]][j] for j in range(len(plans[0]))]]
    done = measure_many(model, tok, rows, fn_ofs, ros=ros, layer=layer, bs=bs)
    e = [readouts.target_error(r["value"], lv, table, by, period=period) for r in done]
    out = {"offline": e[1] - e[0]}
    k = 2
    for where in ("inside", "outside"):
        n = len(dirs[where][0])
        out[f"random_{where}"] = np.mean(e[k : k + n], 0) - e[0] if n else np.full(len(rows), math.nan)
        k += n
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


def _minima_near(sens: np.ndarray, mid_s: np.ndarray, points: np.ndarray, tol: np.ndarray) -> float:
    """Share of `points` with a local minimum of the sensitivity (at a step midpoint) within `tol` of it."""
    mins = [i for i in range(1, len(sens) - 1) if sens[i] <= sens[i - 1] and sens[i] <= sens[i + 1]]
    near = [any(abs(mid_s[i] - x) <= t for i in mins) for x, t in zip(points, tol, strict=True)]
    return float(np.mean(near)) if near else math.nan


def _contrast(v: np.ndarray) -> float:
    return float(np.nanmax(v) / max(float(np.nanmin(v)), 1e-12)) if np.isfinite(v).any() else math.nan


def discreteness_verdict(
    sens: np.ndarray, rand: np.ndarray, mid_s: np.ndarray, knots: np.ndarray, spread: float
) -> dict:
    """Pre-registered criterion (Spokes, not a Ring): "discrete-like" iff (1) a local minimum of the tangential
    sensitivity lies within a quarter of the local knot spacing of >= 75% of the interior knots, and (the shifted-knot
    null) that share beats the same share at the knots displaced by half a level (the midpoints between neighbouring
    knots, tolerance a quarter of their gap) by >= 0.5, so minima everywhere along the path do not count; (2) its
    max/min ratio is >= 2 and >= 2x the random-orthogonal control's, the MEDIAN over the random directions (`rand`
    [directions, steps], or one direction [steps]; 4 directions by default), their spread reported; (3) real rows sit
    near their knots (median within-level RMS offset along the path < half the neighbour spacing); else
    "continuous-like"."""
    gap = np.diff(knots)
    share = _minima_near(sens, mid_s, knots[1:-1], 0.25 * np.minimum(gap[:-1], gap[1:]))
    shifted = _minima_near(sens, mid_s, (knots[1:] + knots[:-1]) / 2, 0.25 * gap)
    ratio = _contrast(np.asarray(sens, float))
    r = np.atleast_2d(np.asarray(rand, float))
    each = [_contrast(row) for row in r]
    finite = [c for c in each if math.isfinite(c)]
    rratio = float(np.median(finite)) if finite else math.nan
    beats_shift = share - (0.0 if math.isnan(shifted) else shifted) >= 0.5
    ok = (share >= 0.75) and beats_shift and ratio >= 2 and (not math.isfinite(rratio) or ratio >= 2 * rratio)
    ok = ok and spread < 0.5
    return {"minima_at_knots": share, "minima_at_shifted_knots": shifted, "beats_shifted_knots": bool(beats_shift),
            "contrast": ratio, "random_contrast": rratio, "random_contrasts": each,
            "random_contrast_range": [min(finite), max(finite)] if finite else None, "occupancy_rms": spread,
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
    n_random: int = 4,
    seed: int = 0,
    bs: int = 8,
) -> dict[str, Any]:
    """Spokes-style discreteness test (Gupta et al.) on DEV rows, in the model's own dtype. The curve arm's path is
    sampled uniformly in arc length (arc_grid); at each point every row's span coordinates are set to the path's (span
    form: the rest of the row kept, never a whole-state replacement). Sensitivity = Hellinger distance between the
    readout's concept distributions (labels + "other") at neighbouring points, per unit arc length, averaged over rows;
    control = the same step along `n_random` random unit directions orthogonal to the span, each its own sensitivity
    profile (`random_by_direction`; `random` is their per-step median; the verdict uses the median direction's contrast
    and reports the spread). Occupancy: real rows (`acts` at `levels`) projected to the nearest path point; their RMS
    offset along the path from their level's knot, in units of the neighbour spacing. `step_over_rounding`: the path
    step against the dtype's rounding of the state (< 4 flags a step the cast to bf16/fp16 may swamp).
    discreteness_verdict applies the criterion."""
    g = arc_grid(fit, per_step)
    pts = np.stack([steer.target(fit, "curve", t) for t in g["t"]])
    ds = float(g["s"][1] - g["s"][0])
    rng = np.random.default_rng(seed)
    span = np.linalg.qr(fit.pca.T)[0].T

    # every edit first (the random steps drawn from the seeded rng in path order), then one measure_many
    plan = [steer.span_fn(fit.pca, p, 1.0) for p in pts]
    for p in pts[:-1]:
        for _ in range(n_random):
            w = rng.standard_normal(len(fit.mean))
            w -= (w @ span.T) @ span
            w /= np.linalg.norm(w)
            plan.append(steer.compose(steer.span_fn(fit.pca, p, 1.0), steer.add_fn(w, ds)))

    def probe(lp: torch.Tensor, idx: np.ndarray) -> np.ndarray:
        return _concepts(lp, [ros[int(i)] for i in idx])

    done = measure_many(model, tok, rows, [lambda i, f=f: f for f in plan], ros=ros, layer=layer, probe=probe, bs=bs)
    on_path = [r["probe"] for r in done[: len(pts)]]
    sens = np.array([float(hellinger(a, b).mean()) / ds for a, b in itertools.pairwise(on_path)])
    by_dir = np.full((n_random, len(pts) - 1), math.nan)  # [direction, step]
    for j in range(len(pts) - 1):
        for m in range(n_random):
            by_dir[m, j] = float(hellinger(on_path[j], done[len(pts) + j * n_random + m]["probe"]).mean()) / ds
    rand = np.median(by_dir, 0).tolist() if n_random else [math.nan] * (len(pts) - 1)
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
        "random_by_direction": by_dir.tolist(),
        "n_random": n_random,
        "occupancy_rms": rms,
        "occupancy_hist": np.histogram(pos, bins=g["s"])[0].tolist(),
        "step": ds,
        "step_over_rounding": ds / rounding if rounding > 0 else math.inf,
        "n_rows": len(rows),
        "n_occupancy": len(coords),
        "dtype": str(dtype),
        **discreteness_verdict(sens, by_dir if n_random else np.array(rand, float), mid, g["knots"], spread),
    }


def sample_completions(
    model: Any,
    tok: Any,
    rows: Sequence[Row],
    *,
    layer: int,
    fn: EditFn | Sequence[EditFn] | None,
    n: int,
    max_new_tokens: int,
    temperature: float = 1.0,
    seed: int = 0,
    bs: int = 8,
) -> list[list[str]]:
    """n sampled completions per row with edit `fn` at `layer` from each row's read position on, generated tokens
    included (None: unsteered): the sampled check of a first-token proxy readout. `fn` may be one edit per row
    (cross-fitted edits: rows sharing an edit object are edited in one call)."""
    from curveline import generate

    def edits_for(chunk: torch.Tensor) -> list[hooks.Edit]:
        if fn is None:
            return []
        start = torch.tensor([rows[int(i)].read_at for i in chunk])
        if callable(fn):
            return [hooks.Edit(layer, fn, start=start)]
        per = [fn[int(i)] for i in chunk]
        return [hooks.Edit(layer, per[js[0]], rows=torch.tensor(js), start=start) for js in _groups(per)]

    return generate.generate(model, tok, [list(r.ids) for r in rows], max_new_tokens=max_new_tokens,
                             temperature=temperature, n=n, seed=seed, edits_for=edits_for, bs=bs)  # fmt: skip
