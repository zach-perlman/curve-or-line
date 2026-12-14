"""Unsteered next-token readouts of many renderings that share a token prefix (a record's formats: the scenario and
log up to the anchor), with that prefix run once per group instead of once per rendering and appended variant.

readouts.next_probs runs every rendering whole, and a second-pass readout once more per appended variant (a 0-100
digit report: 10 forwards of the whole prompt). Here each group's shared prefix (the longest common token prefix of
its renderings, leaving every rendering at least one token) is prefilled once (cache.prefill, left-padded across
`bs` groups), and every (rendering, appended variant) becomes one suffix row: its tokens after the prefix plus the
appended ones, run on its own copy of its group's cache (cache.select: an independent copy, as the gated-DeltaNet
states are updated in place). Rows of different records and lengths share a forward, right-padded: padding after a
row's last real token cannot reach its earlier positions (causal attention, causal conv and recurrence), and the
prefix's left padding is masked as in the uncached path. The reads (positions from the end of prompt + appended, the
candidate sets) and the combination are readouts.next_probs's own (appended, second_reads, combine), so the result is
next_probs's [len(labels)] row per rendering, to rounding: prefix and suffix run through different kernels and batch
layouts (tiny models on CPU, fp32: within 1e-6 of next_probs, tests/test_prefix_reads.py).

Batch size: suffix rows per forward within memory.budget (85% of the job's room; 1 GiB on the CPU) after the prefix
cache, per row cache.member_bytes (its copy of the cache, the largest layer's transient, the attention transient,
its suffix's keys, values and activations) plus its logits (every kept column in the model's dtype, its reads in
fp32 with their softmax), and at most max_rows; rows are sorted by length and a forward keeps at most max_cols
distinct logit columns. A CUDA out-of-memory error halves the rows per forward and retries. Qwen3.8-27B: a row's
cache copy is ~170-220 MB at 400-1200 prefix tokens (memory.kv_bytes; mostly the fp32 DeltaNet states).

Forks (fork, default cache.FORK; CURVELINE_NO_FORK=1 turns them off): a rendering with several appended variants
(the 0-100 report's ten tens digits, an opening's prefixes) and a tail of at least fork_min tokens is one tail row
instead of one row per variant: its tail runs once (its first read, at the prompt's last token, comes from there),
and each variant's appended tokens then run on their own copy of that row's cache (cache.select), right-padded and
discarded. Its cache is kept only if no padding follows its last token, so such a row is always the longest of its
forward (rows of other lengths share it as before, shorter only); it counts 1 + its variants toward max_rows and the
memory budget, so its forks fit the next forward. Screen 2 on Qwen3.8-27B (exp15, perf): 2.08M suffix tokens beside
1.11M prefix tokens, mostly each report's tail re-run once per tens digit. The forks' reads come from a short forward
on the tail's cache rather than from one forward over tail + variant: the same to rounding (tests/test_forks.py).

Falls back to readouts.next_probs (logged) when cached is false or the model's cache cannot be prefilled and copied
(supported: a cache layer attribute cache.expand does not know, a layer that records past states).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch
from torch import Tensor

from curveline import cache, hooks, memory, readouts
from curveline.readouts import Readout

__all__ = ["Reads", "add_perf", "new_perf", "plan", "read", "shared_prefix", "supported"]

log = logging.getLogger("curveline.prefix_reads")

Read = tuple[int, dict[str, list[int]]]  # (position from the end of prompt + appended, candidates)
READ_LOGIT_BYTES = 8  # per vocab entry of each read: its fp32 logits and their softmax


@dataclass
class Reads:
    """read's result, per rendering in input order: value, label mass (Readout.value / Readout.mass, computed per
    readout as readouts.values_and_mass does) and the label probabilities (next_probs's row); plus what ran."""

    values: np.ndarray
    mass: np.ndarray
    probs: list[np.ndarray]
    cached: bool  # the shared-prefix path ran (False: readouts.next_probs, cached off or a fallback)
    fallback: str | None = None  # why the cached path did not run, if asked for
    tokens: dict[str, int] = field(default_factory=dict)  # prefix, suffix (fork: its part on forks), uncached
    records: int = 0  # distinct group keys
    forwards: int = 0
    seconds: float = 0.0
    forked: bool = False  # the cached path ran with forks on (module docstring, "Forks")


def new_perf(prefix_cache: bool) -> dict[str, Any]:
    """A run's summary.json `perf` block, before any read: prefix_cache as asked; add_perf fills the rest."""
    return {"prefix_cache": bool(prefix_cache), "cached": None, "fork": None, "fallback": None, "renderings": 0,
            "records": 0, "seconds": 0.0, "forwards": 0,
            "tokens": {"prefix": 0, "suffix": 0, "fork": 0, "uncached": 0}}  # fmt: skip


def add_perf(perf: dict[str, Any] | None, got: Reads) -> None:
    """Adds one read's counts to `perf` (new_perf; None: nothing): renderings, records (prefix groups), seconds (the
    reads' wall time); forwards and tokens.prefix / suffix run on the cached path (0 on the uncached one), tokens.fork
    the part of suffix appended on forked caches; tokens.uncached, what next_probs runs (every rendering whole, once
    per appended variant); cached: every read took the cached path; fork: every read took it with forks on (False:
    one variant per row, CURVELINE_NO_FORK or fork=False, or the uncached path); fallback: the first reason one did
    not take the cached path."""
    if perf is None:
        return
    perf["renderings"] += len(got.probs)
    perf["records"] += got.records
    perf["seconds"] = round(perf["seconds"] + got.seconds, 3)
    perf["forwards"] += got.forwards
    for k, v in got.tokens.items():
        perf["tokens"][k] = perf["tokens"].get(k, 0) + v
    perf["cached"] = got.cached if perf["cached"] is None else bool(perf["cached"] and got.cached)
    perf["fork"] = got.forked if perf.get("fork") is None else bool(perf["fork"] and got.forked)
    perf["fallback"] = perf["fallback"] or got.fallback


def shared_prefix(seqs: Sequence[Sequence[int]]) -> int:
    """Tokens every sequence shares from the start, at most the shortest length - 1 (each keeps a suffix token)."""
    if not seqs:
        return 0
    n = min(len(s) for s in seqs) - 1
    first = seqs[0]
    for k in range(max(n, 0)):
        t = first[k]
        if any(s[k] != t for s in seqs[1:]):
            return k
    return max(n, 0)


def plan(tok: Any, ro: Readout) -> list[tuple[tuple[int, ...], list[Read]]]:
    """next_probs's forwards for one readout: per appended variant (one empty variant for a one-token readout), the
    tokens appended to the prompt and its reads. An empty first-read set (an opening readout whose openings are all
    paths) reads a stand-in id, zeroed in _combine, as next_probs does."""
    apps = readouts.appended(tok, ro)
    if not apps:
        if any(not ids for ids in ro.candidates.values()):
            raise ValueError(f"empty candidate set in {list(ro.candidates)}")
        return [((), [(-1, ro.candidates)])]
    cands = {k: ids or [0] for k, ids in ro.candidates.items()}
    out = []
    for v, app in enumerate(apps):
        reads: list[Read] = [(-1 - len(app), cands), *readouts.second_reads(ro, v)]
        if any(not ids for _, c in reads[1:] for ids in c.values()):
            raise ValueError("empty candidate set")
        out.append((tuple(app), reads))
    return out


def _combine(ro: Readout, got: list[list[np.ndarray]]) -> np.ndarray:
    """next_probs's combination for one rendering from its reads per variant (got[v][r]: [k] label sums; a one-token
    readout has one variant with one read, a second-pass readout's variants have >= 2)."""
    first = got[0][0][None].copy()
    if len(got) == 1 and len(got[0]) == 1:
        return readouts.combine(ro, first, [])[0]
    empty = [j for j, ids in enumerate(ro.candidates.values()) if not ids]
    first[:, empty] = 0.0
    seconds = [np.prod(np.stack(g[1:]), 0)[None] for g in got]
    return readouts.combine(ro, first, seconds)[0]


def supported(model: Any, pad_id: int) -> str | None:
    """None if the model's cache can be prefilled and copied row-wise (cache.prefill, cache.select), else why not."""
    try:
        base = cache.prefill(model, torch.full((1, 2), pad_id), torch.ones(1, 2, dtype=torch.long))
        cache.select(base, torch.tensor([0, 0]))
    except (ValueError, TypeError, NotImplementedError, AttributeError, KeyError) as e:
        return f"{type(e).__name__}: {e}"
    return None


def _uncached(model: Any, tok: Any, seqs: Sequence[Sequence[int]], ros: Sequence[Readout], bs: int) -> list[np.ndarray]:
    groups: dict[tuple, list[int]] = {}
    for i, ro in enumerate(ros):
        groups.setdefault(ro.key, []).append(i)
    out: list[np.ndarray] = [np.zeros(0)] * len(seqs)
    for idx in groups.values():
        probs = readouts.next_probs(model, tok, [list(seqs[i]) for i in idx], ros[idx[0]], bs=bs)
        for j, i in enumerate(idx):
            out[i] = probs[j]
    return out


@dataclass(frozen=True)
class _Row:
    item: int
    group: int  # row of the cache it continues: the chunk's prefix cache; a fork, its tail row's in the tail batch
    ids: tuple[int, ...]  # tokens after that cache: the rendering's after the prefix (and the appended ones), a fork's
    reads: tuple[Read, ...]  # (position from the end of ids, candidates)
    dest: tuple[tuple[tuple[int, int], ...], ...]  # per read, the (variant, read) slots of plan()'s reads it fills
    forks: tuple[_Row, ...] = ()  # a tail row: its variants, each run on a copy of this row's cache after ids

    @property
    def units(self) -> int:
        """Cache copies the row stands for: itself and its forks (max_rows and the memory budget count these)."""
        return 1 + len(self.forks)


def _cols(rows: Sequence[_Row]) -> list[int]:
    return sorted({len(r.ids) + p for r in rows for p, _ in r.reads})


def _sets(cands: dict[str, list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(sorted(set(ids))) for ids in cands.values())


def _plain(item: int, group: int, tail: tuple[int, ...], pl: list[tuple[tuple[int, ...], list[Read]]]) -> list[_Row]:
    """The rows of one rendering without forks: per appended variant, its tail + appended tokens and its reads."""
    return [_Row(item, group, tail + app, tuple(reads), tuple(((v, q),) for q in range(len(reads))))
            for v, (app, reads) in enumerate(pl)]  # fmt: skip


def _forked(item: int, group: int, tail: tuple[int, ...], pl: list[tuple[tuple[int, ...], list[Read]]]) -> _Row | None:
    """One rendering's tail row with its variants as forks: a read at or after a variant's first appended token is
    read in that fork, an earlier one (the first read, at the prompt's last token) in the tail, once for every variant
    that asks for it. None (plain rows instead) when a variant appends nothing or reads before the tail."""
    reads: list[Read] = []
    dest: list[list[tuple[int, int]]] = []
    seen: dict[tuple, int] = {}
    forks = []
    for v, (app, rs) in enumerate(pl):
        k = len(app)
        if not k:
            return None
        f_reads, f_dest = [], []
        for q, (p, cands) in enumerate(rs):
            if p >= -k:
                f_reads.append((p, cands))
                f_dest.append(((v, q),))
                continue
            if p + k < -len(tail):
                return None
            key = (p + k, _sets(cands))
            if key not in seen:
                seen[key] = len(reads)
                reads.append((p + k, cands))
                dest.append([])
            dest[seen[key]].append((v, q))
        if f_reads:
            forks.append(_Row(item, -1, tuple(app), tuple(f_reads), tuple(f_dest)))
    return _Row(item, group, tail, tuple(reads), tuple(map(tuple, dest)), tuple(forks))


@torch.no_grad()
def _forward(
    model: Any, base: Any, pmask: Tensor, rows: Sequence[_Row], pad_id: int, keep_cache: bool = False
) -> tuple[list[list[np.ndarray]], Any, Tensor]:
    """One right-padded suffix forward of `rows` on copies of their groups' rows of `base` (pmask: its mask, on the
    CPU); per row, per read, the [k] candidate sums (fp64). keep_cache: also the forward's cache and full mask (the
    rows whose forks continue from it must be the longest, so that no padding follows them), else None."""
    device = hooks.device_of(model)
    b, L = len(rows), max(len(r.ids) for r in rows)
    ids = torch.full((b, L), pad_id, dtype=torch.long)
    smask = torch.zeros((b, L), dtype=pmask.dtype)
    for j, r in enumerate(rows):
        ids[j, : len(r.ids)] = torch.tensor(r.ids)
        smask[j, : len(r.ids)] = 1
    which = torch.tensor([r.group for r in rows])
    full = torch.cat([pmask[which], smask], 1)
    mask = full.to(device)
    keep = torch.tensor(_cols(rows), device=device)
    big = cache.select(base, which)
    out = model(input_ids=ids.to(device), attention_mask=mask, position_ids=cache._position_ids(mask)[:, -L:],
                use_cache=True, logits_to_keep=keep, **{cache._cache_kw(model): big})  # fmt: skip
    if not keep_cache:
        big = None
    logits = out.logits  # [b, len(keep), V] in the model's dtype; only the read (row, column) pairs go to fp32
    del out
    at = {int(c): k for k, c in enumerate(keep.tolist())}
    got: list[list[np.ndarray]] = [[np.zeros(0)] * len(r.reads) for r in rows]
    by_sets: dict[tuple, list[tuple[int, int]]] = {}
    for j, r in enumerate(rows):
        for q, (_, cands) in enumerate(r.reads):
            by_sets.setdefault(_sets(cands), []).append((j, q))
    for sets, where in by_sets.items():
        js = torch.tensor([j for j, _ in where], device=device)
        cs = torch.tensor([at[len(rows[j].ids) + rows[j].reads[q][0]] for j, q in where], device=device)
        p = logits[js, cs].float().softmax(-1)  # [n, V], as hooks.forward's fp32 logits
        sums = torch.stack([p[:, list(s)].sum(-1) for s in sets], -1).double().cpu().numpy()
        for (j, q), x in zip(where, sums, strict=True):
            got[j][q] = x
    return got, big, full


def _row_bytes(model: Any, base: Any, R: int) -> Callable[[int, int, int, int], float]:
    """(length, keys, n_cols, n_reads) -> bytes of one suffix row of `length` tokens over `keys` keys on a copy of one
    of the R rows of `base` (cache.member_bytes without its logits), plus its logits: n_cols kept columns of the
    model's output (OUT_LOGIT_BYTES per entry) and n_reads of them in fp32 with their softmax (READ_LOGIT_BYTES)."""
    cfg = model.config
    t = cfg.get_text_config()
    row, layer, kv = cache.cache_bytes(base) / R, cache._largest_layer(base) / R, cache._kv_per_token(base, R)
    hidden, vocab = int(t.hidden_size), int(t.vocab_size)
    out = next(model.parameters()).element_size()

    def size(length: int, keys: int, n_cols: int, n_reads: int) -> float:
        mem = cache.member_bytes(row, layer, memory.attn_bytes(cfg, length, keys), length, kv, hidden, 0, vocab)
        return mem + vocab * (n_cols * out + n_reads * READ_LOGIT_BYTES)

    return size


def _run(model: Any, base: Any, pmask: Tensor, rows: Sequence[_Row], pad_id: int, budget: float, max_rows: int,
         max_cols: int, stats: dict[str, int], got: list[list[list[Any]]]) -> None:  # fmt: skip
    """Forwards of `rows` (sorted by length) on copies of their rows of `base`, filling got[item][variant][read].
    Rows per forward: at most max_rows units (_Row.units) within the budget after `base`, at most max_cols distinct
    logit columns, and a row with forks only as the longest of its forward (no padding after it). After a forward
    with such rows, their forks run the same way on copies of its cache, within the budget left beside it. A CUDA
    out-of-memory error halves the units per forward and retries."""
    room = budget - cache.cache_bytes(base)
    keys0 = int(pmask.shape[1])
    size = _row_bytes(model, base, int(pmask.shape[0]))
    start, cap = 0, max_rows
    while start < len(rows):
        end, units = start + 1, rows[start].units
        while end < len(rows) and units + rows[end].units <= cap:
            cand = rows[start : end + 1]
            tails = [len(r.ids) for r in rows[start:end] if r.forks]
            if tails and len(rows[end].ids) > min(tails):
                break
            n_cols, reads = len(_cols(cand)), max(len(r.reads) for r in cand)
            L = len(cand[-1].ids)
            if n_cols > max_cols or (units + rows[end].units) * size(L, keys0 + L, n_cols, reads) > room:
                break
            units += rows[end].units
            end += 1
        batch = rows[start:end]
        forks = [replace(f, group=j) for j, r in enumerate(batch) for f in r.forks]
        try:
            res, tail_cache, tail_mask = _forward(model, base, pmask, batch, pad_id, keep_cache=bool(forks))
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
            cap = max(1, sum(r.units for r in batch) // 2)
            torch.cuda.empty_cache()
            continue
        stats["forwards"] += 1
        for r, x in zip(batch, res, strict=True):
            for slots, sums in zip(r.dest, x, strict=True):
                for v, q in slots:
                    got[r.item][v][q] = sums
        if forks:
            forks.sort(key=lambda f: len(f.ids))
            _run(model, tail_cache, tail_mask, forks, pad_id, budget - cache.cache_bytes(base), max_rows, max_cols,
                 stats, got)  # fmt: skip
        del tail_cache
        start = end


def _cached(model: Any, tok: Any, seqs: Sequence[Sequence[int]], ros: Sequence[Readout], groups: Sequence[Hashable],
            bs: int, pad_id: int, max_rows: int, max_cols: int, mem_bytes: int | None,
            stats: dict[str, int], fork: bool, fork_min: int) -> list[np.ndarray]:  # fmt: skip
    plans = {ro.key: plan(tok, ro) for ro in ros}
    members: dict[Hashable, list[int]] = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    keyed = [(shared_prefix([seqs[i] for i in idx]), idx) for idx in members.values()]
    keyed.sort(key=lambda x: x[0])
    got: list[list[list[Any]]] = [[[None] * len(reads) for _, reads in plans[ro.key]] for ro in ros]
    device = hooks.device_of(model)
    for c in range(0, len(keyed), max(1, bs)):
        chunk = keyed[c : c + max(1, bs)]
        pids, pmask = hooks.pad_left([list(seqs[idx[0]][:P]) for P, idx in chunk], pad_id)
        base = cache.prefill(model, pids, pmask)
        stats["forwards"] += 1
        stats["prefix"] += sum(P for P, _ in chunk)
        rows = []
        for g, (P, idx) in enumerate(chunk):
            for i in idx:
                tail, pl = tuple(seqs[i][P:]), plans[ros[i].key]
                row = _forked(i, g, tail, pl) if fork and len(pl) > 1 and len(tail) >= fork_min else None
                rows += _plain(i, g, tail, pl) if row is None else [row]
                forked = 0 if row is None else sum(len(f.ids) for f in row.forks)
                stats["suffix"] += sum(len(tail) + len(app) for app, _ in pl) if row is None else len(tail) + forked
                stats["fork"] += forked
        rows.sort(key=lambda r: len(r.ids))
        _run(model, base, pmask, rows, pad_id, memory.budget(device, mem_bytes) or 1 << 30, max_rows, max_cols,
             stats, got)  # fmt: skip
        del base
    return [_combine(ro, g) for ro, g in zip(ros, got, strict=True)]


def read(
    model: Any,
    tok: Any,
    seqs: Sequence[Sequence[int]],
    ros: Sequence[Readout],
    groups: Sequence[Hashable],
    *,
    bs: int = 8,
    cached: bool = True,
    max_rows: int = 64,
    max_cols: int = 32,
    mem_bytes: int | None = None,
    fork: bool | None = None,
    fork_min: int = cache.FORK_MIN_SUFFIX,
) -> Reads:
    """Each token sequence's readout (ros[i]) at its end, as readouts.next_probs reads it; renderings with equal
    groups[i] share their common prefix (module docstring). bs: groups per prefill, rows per forward of the uncached
    fallback. fork (default cache.FORK): a rendering with several appended variants and a tail of at least fork_min
    tokens runs its tail once and each variant on a copy of its cache (module docstring, "Forks")."""
    if not len(seqs) == len(ros) == len(groups):
        raise ValueError(f"{len(seqs)} sequences, {len(ros)} readouts, {len(groups)} group keys")
    t0 = time.monotonic()
    fork = cache.FORK if fork is None else bool(fork)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    why = None if not cached or not seqs else supported(model, pad_id)
    stats = {"prefix": 0, "suffix": 0, "fork": 0, "forwards": 0}
    if why is not None:
        log.warning(f"prefix_reads: {type(model).__name__} falls back to readouts.next_probs ({why})")
    on = bool(cached and why is None and seqs)
    if on:
        probs = _cached(model, tok, seqs, ros, groups, bs, pad_id, max_rows, max_cols, mem_bytes, stats, fork,
                        fork_min)  # fmt: skip
    else:
        probs = _uncached(model, tok, seqs, ros, bs)
    values, mass = np.full(len(seqs), np.nan), np.full(len(seqs), np.nan)
    by_key: dict[tuple, list[int]] = {}
    for i, ro in enumerate(ros):
        by_key.setdefault(ro.key, []).append(i)
    for idx in by_key.values():
        ro = ros[idx[0]]
        p = np.stack([probs[i] for i in idx])
        values[idx], mass[idx] = ro.value(p), ro.mass(p)
    forwards, tokens = stats.pop("forwards"), stats
    apps = {ro.key: [len(app) for app, _ in plan(tok, ro)] for ro in ros}
    tokens["uncached"] = sum(len(s) + a for s, ro in zip(seqs, ros, strict=True) for a in apps[ro.key])
    return Reads(values, mass, probs, cached=on, fallback=why, tokens=tokens, records=len(set(groups)),
                 forwards=forwards, seconds=time.monotonic() - t0, forked=on and fork)  # fmt: skip
