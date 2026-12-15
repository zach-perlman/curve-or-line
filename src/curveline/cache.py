"""Cached-prefix forwards: each prompt's shared prefix runs once, then many edit conditions run as batches of short
suffix forwards on independent copies of that cache (the edit-heavy passes: arms x lambdas x targets, patches,
calibration). Exact because edits start at or after the first suffix token and only suffix logits are read: every
prefix position is unedited, so its keys, values and recurrent state are the same under every condition.

Conventions
- A Job is one row: `ids` the whole sequence of the forward (the prompt, plus the appended tokens of a follow
  readout), `suffix` its last tokens, recomputed under every condition (>= 1; the cache holds ids[:-suffix]),
  `logit_pos` the positions (negative, from the end of ids, each >= -suffix) whose logits come back. Examples: decision
  read suffix 1, logit_pos (-1,); last-3-token edit scope suffix 3; an edit at a source token j tokens before the end
  suffix j; a follow readout ids + appended, suffix 1 + len(appended), logit_pos (-(1 + len(appended)), -len(path),
  ..., -1).
- A condition maps a job index to that job's edits (or None: no edit): hooks.Edit with `rows` ignored and an int
  `start` (and optional int `span`) counted from the end of ids, start >= -suffix. Equal fn objects are batched into
  one hook call, so share fn objects across jobs where the edit is the same.
- Every batch holds, per job, a clean member (no edit) and one member per condition. Chunk.clean comes from the same
  forward as Chunk.logits, so path and kernel differences cancel in KL: an identity edit is bit-equal to it in most
  layouts and otherwise differs only by the rounding of its batch position (tests: <= 1e-8 logits, KL < 1e-9 on CPU
  fp32). Take KL against the chunk's own clean (Chunk.kl, fp64).
- transformers 5.x updates linear-attention (gated DeltaNet) conv and recurrent states in place (copy_) and its
  Cache.batch_repeat_interleave fails on them, so every batch runs on `expand`: an independent copy of the prefix
  cache with each row repeated. Sliding-window layers (Gemma 2 / 4) and Gemma 4's KV-shared tail need nothing more.
- Prefill: jobs whose prefix has >= solo_tokens tokens run one at a time (no padding, so the expanded batch has no
  padding either); shorter ones in left-padded groups of prefill_bs, by length.
- Batch size: members per forward within mem_bytes (default memory.budget: 85% of gpu.room_gb(), the job's room
  under its declared gpu_gb, which the lanes runner enforces; a job without one: of the card's free memory; 1 GiB on
  CPU) and max_batch, after the prefix cache itself (kept while its copies run). Per member (member_bytes): its copy
  of the prefix cache (measured), one layer's transient at a time (the largest layer's new keys / values or recurrent
  state, plus memory.attn_bytes: keys and values repeated to every query head for a suffix of > 1 token, the math
  kernel's scores where head_dim > 256), the suffix's own keys / values and activations, and its logits at
  KL_LOGIT_BYTES per entry. The old flat x1.5 on the cache overcounted: only one layer is transient at a time, so the
  cache term is ~1.02-1.2x the copy (Qwen3.8-27B, Gemma-4-31B-it). A group always gets at least one condition; a
  CUDA out-of-memory error halves the conditions per forward and retries.
- A job whose suffix is its whole sequence (an edit at the first token) has no prefix to share: it runs from an empty
  cache, one condition per forward.
- Numerics: prefix and suffix run through different kernels (chunked vs recurrent DeltaNet, prefill vs decode
  attention) and batch layouts, so the path matches hooks.forward to rounding, not bit for bit (tiny models on CPU:
  log-probs within 1e-4 in fp32). Compare conditions within this path; hooks.self_test stays on hooks.forward.
- Gemma 4's KV-shared tail reuses keys / values of earlier layers: an edit at an earlier (source) token at a block
  whose next layer is KV-shared never reaches later tokens (the tiny model shows it). Pick source-edit layers below
  the shared tail (models.describe: num_kv_shared_layers).
- Forks (Job.forks): token tuples appended after ids, each on its own copy of a member's cache after its suffix
  forward (select), so a readout's appended variants (the 0-100 digit report's ten tens digits, an opening's
  prefixes) share one suffix forward per member instead of re-running the suffix once per variant. Fork forwards are
  right-padded (their caches are discarded: padding after a row's last real token cannot reach its earlier
  positions) and run each member's edits with absolute starts, so an edit with no span keeps covering the appended
  tokens, as it does when they are part of ids. Chunk.forks / fork_clean hold their logits at fork_pos (padded with
  each fork's last position). Memory: a fork member is a full cache copy (the DeltaNet states are updated in place),
  so the conditions per forward are planned for the member and its forks together; a group whose jobs cannot each
  have two members (clean and one condition) with their forks runs job by job (a copy of its prefix row), so that a
  forward holds as many conditions as fit rather than half its members clean; the fork rows run in sub-batches
  within what is left (an out-of-memory error halves them). Numerics: the variants' logits now come from
  a short forward on the suffix's cache instead of one forward over suffix + variant, a different kernel and batch
  layout, so they match the per-variant jobs to rounding (tests/test_forks.py, tiny models on CPU in fp32).
"""

from __future__ import annotations

import copy
import inspect
import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from curveline import hooks, memory

__all__ = ["FORK", "FORK_MIN_SUFFIX", "Chunk", "Cond", "Job", "cache_bytes", "expand", "member_bytes", "prefill",
           "run", "select", "step"]  # fmt: skip

# bytes per logit entry and member: the step's fp32 logits (4), measure_many's softmax (4) and Chunk.kl's fp64
# log-softmax, exp, difference and product alive together (4 x 8); the bf16 output is freed when step returns
KL_LOGIT_BYTES = 40
# appended variants run as forks (Job.forks) in passes.measure_many and prefix_reads only with CURVELINE_FORK=1 (off by
# default since 2026-12-15): on the H200 with Qwen3.8-27B forks were slower (150 s vs 85 s on the final screen's smoke
# set) and moved the tool-call action readout by up to 0.17 against single-prompt reads (0.04 without forks); the
# default runs one whole suffix (or rendering tail) per variant. CURVELINE_NO_FORK=1 is still honoured (off).
FORK = os.environ.get("CURVELINE_FORK", "").strip().lower() in ("1", "true", "yes") and os.environ.get(
    "CURVELINE_NO_FORK", ""
).strip().lower() not in ("1", "true", "yes")
# shortest suffix (tail) whose variants are forked: forking saves (variants - 1) x suffix tokens but adds a forward,
# which on the box costs more than a few tokens' compute (an estimate from the screen 2 perf block, not a measurement)
FORK_MIN_SUFFIX = 4


@dataclass(frozen=True)
class Job:
    ids: Sequence[int]
    suffix: int = 1
    logit_pos: tuple[int, ...] = (-1,)
    read_pos: tuple[int, ...] | None = None  # where read_layers are read (negative, inside the suffix); None: run's
    forks: tuple[tuple[int, ...], ...] = ()  # token tuples, each appended after ids on its own copy of the cache
    fork_pos: tuple[tuple[int, ...], ...] = ()  # per fork, logit positions (negative, from the end of ids + fork)


Cond = Callable[[int], Sequence[hooks.Edit] | None]  # job index -> its edits (None or (): no edit)


@dataclass
class Chunk:
    """One batch: R jobs, each clean and under C conditions (the same C for every job of the chunk)."""

    jobs: np.ndarray  # [R] job indices
    conds: np.ndarray  # [C] condition indices
    logits: Tensor  # [R, C, P, V] fp32 at each job's logit_pos, on the model's device
    clean: Tensor  # [R, P, V] fp32, no edit, same forward
    acts: dict[int, Tensor]  # read layer -> [R, C, n_read, d] fp32 (CPU)
    clean_acts: dict[int, Tensor]  # read layer -> [R, n_read, d]
    forks: Tensor | None = None  # [R, C, F, P_fork, V] fp32 at each fork's fork_pos (jobs with forks), model's device
    fork_clean: Tensor | None = None  # [R, F, P_fork, V]

    def kl(self) -> Tensor:
        """[R, C, P] KL(condition || clean) in nats at each logit position, in fp64 (an fp32 sum over the vocabulary
        has a floor near 1e-7 nats), on the model's device."""
        lp, lp0 = self.logits.double().log_softmax(-1), self.clean.double().log_softmax(-1)[:, None]
        return (lp.exp() * (lp - lp0)).sum(-1).clamp_min(0)


# ---------------------------------------------------------------------------------------------------------------
# Cache copies
# ---------------------------------------------------------------------------------------------------------------

_STATES = frozenset({"keys", "values", "conv_states", "recurrent_states"})  # batch-first tensors of cache layers


def _states(layer: Any) -> Iterator[Tensor]:
    for name in _STATES:
        v = getattr(layer, name, None)
        for t in v.values() if isinstance(v, dict) else [v]:
            if isinstance(t, Tensor) and t.dim() >= 2:
                yield t


def _batch(cache: Any) -> int:
    for layer in cache.layers:
        for t in _states(layer):
            return int(t.shape[0])
    raise ValueError("the cache holds no states yet (run prefill first)")


def cache_bytes(cache: Any) -> int:
    """Bytes of every batched state tensor in the cache (keys, values, conv and recurrent states)."""
    return sum(t.numel() * t.element_size() for layer in cache.layers for t in _states(layer))


def _dup(name: str, v: Any, pick: Callable[[Tensor], Tensor], rows: int) -> Any:
    if isinstance(v, Tensor):
        if v.dim() < 2:
            return v.clone()  # counters (cumulative_length_linear is updated in place), empty placeholders
        if name not in _STATES or v.shape[0] != rows:
            raise ValueError(f"cache attribute {name!r} {tuple(v.shape)}: not a known batch-first state; extend expand")
        return pick(v)
    if isinstance(v, dict):
        return {k: _dup(name, x, pick, rows) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        if any(isinstance(x, Tensor) for x in v):
            raise ValueError(f"cache attribute {name!r} holds a tensor list (past recording?): not supported")
        return type(v)(v)
    return v  # ints, bools, None, dtypes, devices: immutable


def _copy(cache: Any, pick: Callable[[Tensor], Tensor]) -> Any:
    rows = _batch(cache)
    new = copy.copy(cache)
    new.layers = []
    for layer in cache.layers:
        if getattr(layer, "record_past", False):
            raise ValueError(f"{type(layer).__name__} records past states: not supported")
        lay = copy.copy(layer)
        for name, v in vars(layer).items():
            setattr(lay, name, _dup(name, v, pick, rows))
        new.layers.append(lay)
    return new


def expand(cache: Any, reps: int) -> Any:
    """An independent copy of `cache` with each batch row repeated `reps` times (row r -> rows r * reps .. r * reps +
    reps - 1). Every state tensor is new, so in-place updates of the copy never reach `cache`."""
    return _copy(cache, lambda t: t.repeat_interleave(reps, dim=0))


def select(cache: Any, rows: Tensor) -> Any:
    """An independent copy of `cache` whose row j is the cache's row rows[j] (rows may repeat, in any order): expand
    for rows of different multiplicities (generate's prompt-shared prefill)."""
    return _copy(cache, lambda t: t.index_select(0, rows.to(t.device)))


# ---------------------------------------------------------------------------------------------------------------
# Forwards
# ---------------------------------------------------------------------------------------------------------------


def _cache_kw(model: nn.Module) -> str:
    params = inspect.signature(model.forward).parameters
    return "cache" if "cache" in params else "past_key_values"


def _position_ids(mask: Tensor) -> Tensor:
    return (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 1)


@torch.no_grad()
def prefill(model: Any, ids: Tensor, mask: Tensor) -> Any:
    """DynamicCache of a left-padded prefix batch (ids, mask [b, t]) on the model's device; no hooks."""
    from transformers import DynamicCache

    device = hooks.device_of(model)
    ids, mask = ids.to(device), mask.to(device)
    cache = DynamicCache(config=model.config)
    model(input_ids=ids, attention_mask=mask, position_ids=_position_ids(mask), use_cache=True, logits_to_keep=1,
          **{_cache_kw(model): cache})  # fmt: skip
    return cache


@torch.no_grad()
def step(
    model: nn.Module,
    cache: Any,
    suffix_ids: Tensor,
    mask: Tensor,
    *,
    edits: Sequence[hooks.Edit] = (),
    cols: Sequence[int] = (-1,),
    read_layers: Sequence[int] = (),
    read_pos: Sequence[int] = (),
) -> tuple[Tensor, dict[int, Tensor]]:
    """Forward suffix_ids [b, s] on top of `cache` (consumed: pass a copy) with `edits` active. mask [b, total] is the
    FULL mask (prefix + suffix), so edit and read positions are counted as in one uncached forward. Returns fp32
    logits [b, len(cols)] at suffix columns `cols` (negative, from the end) and reads {layer: [b, n_read, d]}."""
    device = hooks.device_of(model)
    suffix_ids, mask = suffix_ids.to(device), mask.to(device)
    b, s = suffix_ids.shape
    pos = None if not read_layers else torch.tensor(list(read_pos)).expand(b, -1)
    keep = torch.tensor([s + c for c in cols], device=device)  # suffix columns: no lm_head over a long suffix, and
    # a tensor (not an int) also keeps Gemma 4 from slicing its KV-shared tail to the last positions
    with hooks.hooked(model, edits, read_layers, pos) as acts:
        out = model(input_ids=suffix_ids, attention_mask=mask, position_ids=_position_ids(mask)[:, -s:],
                    use_cache=True, logits_to_keep=keep, **{_cache_kw(model): cache})  # fmt: skip
    return out.logits.float(), dict(acts)


# ---------------------------------------------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------------------------------------------


def _read_pos(job: Job, default: Sequence[int], read_layers: Sequence[int]) -> tuple[int, ...]:
    return () if not read_layers else tuple(job.read_pos if job.read_pos is not None else default)


def _check(job: Job, read_pos: Sequence[int]) -> None:
    if job.suffix < 1 or len(job.ids) < job.suffix:
        raise ValueError(f"suffix {job.suffix} must be >= 1 and within the sequence ({len(job.ids)} ids)")
    if not job.logit_pos or any(not -job.suffix <= p <= -1 for p in (*job.logit_pos, *read_pos)):
        raise ValueError(f"logit / read positions {job.logit_pos} / {tuple(read_pos)} outside the suffix {job.suffix}")
    if len(job.fork_pos) != len(job.forks) or any(not f for f in job.forks):
        raise ValueError(f"{len(job.forks)} forks (each >= 1 token) need as many fork_pos, got {len(job.fork_pos)}")
    for f, ps in zip(job.forks, job.fork_pos, strict=True):
        if not ps or any(not -len(f) <= p <= -1 for p in ps):
            raise ValueError(f"fork positions {ps} outside the fork's {len(f)} tokens")


def _member_edits(es: Sequence[hooks.Edit] | None, suffix: int) -> list[hooks.Edit]:
    out = []
    for e in es or ():
        if isinstance(e.start, Tensor) or not -suffix <= int(e.start) <= -1:
            raise ValueError(f"edit start {e.start!r} must be an int in [-{suffix}, -1] (inside the suffix)")
        span = None if e.span is None else int(e.span)  # type: ignore[arg-type]
        if isinstance(e.span, Tensor) or (span is not None and (span < 1 or int(e.start) + span > 0)):
            raise ValueError(f"edit span {e.span!r} must be an int >= 1 ending inside the sequence")
        out.append(replace(e, start=int(e.start), span=span))
    return out


def _batched(members: list[list[hooks.Edit]]) -> list[hooks.Edit]:
    """Per-member edits -> one hooks.Edit per (layer, fn, start, span) over the members that share it."""
    groups: dict[tuple, tuple[hooks.Edit, list[int]]] = {}
    for m, es in enumerate(members):
        for e in es:
            groups.setdefault((e.layer, id(e.fn), e.start, e.span), (e, []))[1].append(m)
    return [replace(e, rows=torch.tensor(ms)) for e, ms in groups.values()]


def _budget(device: torch.device, mem_bytes: int | None) -> int:
    """Bytes the next batch may use (memory.budget), 1 GiB on the CPU."""
    got = memory.budget(device, mem_bytes)
    return 1 << 30 if got is None else got


def _largest_layer(cache: Any) -> int:
    """Bytes of the cache's largest layer (all rows): what one layer's update holds twice for a moment."""
    return max((sum(t.numel() * t.element_size() for t in _states(layer)) for layer in cache.layers), default=0)


def member_bytes(cache_row: float, layer_row: float, attn: float, suffix: int, kv_token: float, hidden: int,
                 n_logits: int, vocab: int) -> float:  # fmt: skip
    """Bytes one member of a cached batch needs (module docstring, "Batch size"): its cache copy (cache_row), the
    largest layer's transient copy (layer_row), the worst attention transient (attn), its suffix's keys / values and
    activations, its logits."""
    act = suffix * (kv_token + memory.ACT_PER_HIDDEN * hidden)
    return cache_row + layer_row + attn + act + n_logits * vocab * KL_LOGIT_BYTES


def _kv_per_token(cache: Any, rows: int) -> float:
    """Bytes of attention keys and values per token per row in `cache` (what each suffix token adds)."""
    total = 0.0
    for layer in cache.layers:
        k, v = getattr(layer, "keys", None), getattr(layer, "values", None)
        if isinstance(k, Tensor) and isinstance(v, Tensor) and k.dim() == 4 and k.shape[-2] > 0:
            total += (k.numel() * k.element_size() + v.numel() * v.element_size()) / (rows * k.shape[-2])
    return total


def _empty(model: Any) -> Any:
    from transformers import DynamicCache

    return DynamicCache(config=model.config)


def _hidden(model: Any) -> int:
    return int(model.config.get_text_config().hidden_size)


def _vocab(model: Any) -> int:
    return int(model.config.get_text_config().vocab_size)


def _groups(jobs: Sequence[Job], prefill_bs: int, solo_tokens: int, read_pos: list[tuple]) -> list[list[int]]:
    """Job indices per prefill group: same (suffix, logit_pos, read_pos, whether there is a prefix, forks' lengths
    and positions), by prefix length; long prefixes alone."""
    keyed: dict[tuple, list[int]] = {}
    for i, j in enumerate(jobs):
        forks = (tuple(len(f) for f in j.forks), tuple(map(tuple, j.fork_pos)))
        keyed.setdefault((j.suffix, tuple(j.logit_pos), read_pos[i], len(j.ids) == j.suffix, forks), []).append(i)
    out: list[list[int]] = []
    for idx in keyed.values():
        idx = sorted(idx, key=lambda i: len(jobs[i].ids) - jobs[i].suffix)
        short = [i for i in idx if len(jobs[i].ids) - jobs[i].suffix < solo_tokens]
        out += [short[c : c + prefill_bs] for c in range(0, len(short), prefill_bs)]
        out += [[i] for i in idx if len(jobs[i].ids) - jobs[i].suffix >= solo_tokens]
    return out


@torch.no_grad()
def run(
    model: nn.Module,
    jobs: Sequence[Job],
    conds: Sequence[Cond | None],
    *,
    pad_id: int,
    read_layers: Sequence[int] = (),
    read_pos: Sequence[int] = (-1,),
    prefill_bs: int = 8,
    solo_tokens: int = 512,
    max_batch: int = 256,
    mem_bytes: int | None = None,
) -> Iterator[Chunk]:
    """Every job clean and under every condition (module docstring), as Chunks of R jobs x C conditions; each job's
    prefix runs once. read_layers: fp32 block outputs at each job's read_pos (else `read_pos`; negative, inside its
    suffix). With no conditions, the chunks carry the clean pass only (C = 0)."""
    reads = [_read_pos(job, read_pos, read_layers) for job in jobs]
    for job, rp in zip(jobs, reads, strict=True):
        _check(job, rp)
    device = hooks.device_of(model)
    vocab = _vocab(model)
    hidden = _hidden(model)
    for group in _groups(jobs, prefill_bs, solo_tokens, reads):
        s, cols, rp = jobs[group[0]].suffix, list(jobs[group[0]].logit_pos), reads[group[0]]
        ids, mask = hooks.pad_left([list(jobs[i].ids) for i in group], pad_id)
        R = len(group)
        forks = [jobs[i].forks for i in group]  # the same lengths and positions across the group (_groups)
        fork_pos = jobs[group[0]].fork_pos
        base = prefill(model, ids[:, :-s], mask[:, :-s]) if ids.shape[1] > s else None
        if base is None:  # no prefix (an edit at the first token): nothing to share, one condition per forward
            k_max, fit = 1, 1
        else:  # per member (member_bytes); the prefix cache itself stays while its copies run; an OOM halves
            # the batch and retries
            row = cache_bytes(base) / R
            per_member = member_bytes(row, _largest_layer(base) / R, memory.attn_bytes(model.config, s, ids.shape[1]),
                                      s, _kv_per_token(base, R), hidden, len(cols), vocab)  # fmt: skip
            if fork_pos:  # a member's forks, planned to fit beside it (the fork stage sub-batches what does not)
                kv, lf = _kv_per_token(base, R), max(len(f) for f in forks[0])
                per_member += len(fork_pos) * member_bytes(
                    row + s * kv, _largest_layer(base) / R, memory.attn_bytes(model.config, lf, ids.shape[1] + lf), lf,
                    kv, hidden, max(map(len, fork_pos)), vocab,
                )  # fmt: skip
            room = _budget(device, mem_bytes) - R * row
            fit = int(room // max(per_member, 1))
            members = max(2 * R, min(max_batch, fit))
            k_max = max(1, members // R - 1)
        # forks that do not fit two members per job run job by job (a copy of its prefix row), so that each forward
        # holds as many conditions as fit beside their forks rather than one condition and a clean member per job
        split = bool(fork_pos) and base is not None and R > 1 and fit < 2 * R
        for part in [[j] for j in range(R)] if split else [list(range(R))]:
            sub, p_ids, p_mask = (
                (select(base, torch.tensor(part)), ids[part], mask[part]) if split else (base, ids, mask)
            )
            p_group, p_forks, Rp = [group[j] for j in part], [forks[j] for j in part], len(part)
            kp = max(1, min(max_batch, fit) - 1) if split else k_max
            c0 = 0
            while c0 < max(len(conds), 1):
                cs = list(range(c0, min(len(conds), c0 + kp)))
                k = len(cs) + 1  # members per job: clean first, then the conditions
                per: list[list[hooks.Edit]] = []
                for i in p_group:
                    per.append([])
                    per += [_member_edits(conds[c](i) if conds[c] is not None else None, s) for c in cs]  # type: ignore[misc]
                try:
                    big = expand(sub, k) if sub is not None else _empty(model)
                    logits, acts = step(model, big, p_ids[:, -s:].repeat_interleave(k, 0),
                                        p_mask.repeat_interleave(k, 0), edits=_batched(per), cols=cols,
                                        read_layers=read_layers, read_pos=rp)  # fmt: skip
                except torch.cuda.OutOfMemoryError:
                    big = None
                    if kp == 1:
                        raise
                    kp = max(1, kp // 2)  # the estimate was off: half the conditions per forward, same chunk again
                    torch.cuda.empty_cache()
                    continue
                fl = None
                if fork_pos:  # big now holds every member's prefix + suffix: its forks run on copies of it
                    fl = _fork_logits(model, base, big, p_mask.repeat_interleave(k, 0), per, p_forks, fork_pos, k,
                                      pad_id, mem_bytes, max_batch).view(Rp, k, len(fork_pos), -1, vocab)  # fmt: skip
                del big
                c0 += max(len(cs), 1)
                logits = logits.view(Rp, k, len(cols), -1)
                shaped = {ly: a.view(Rp, k, *a.shape[1:]) for ly, a in acts.items()}
                yield Chunk(
                    jobs=np.array(p_group),
                    conds=np.array(cs, dtype=int),
                    logits=logits[:, 1:],
                    clean=logits[:, 0],
                    acts={ly: a[:, 1:] for ly, a in shaped.items()},
                    clean_acts={ly: a[:, 0] for ly, a in shaped.items()},
                    forks=None if fl is None else fl[:, 1:],
                    fork_clean=None if fl is None else fl[:, 0],
                )
            del sub
        del base


@torch.no_grad()
def _fork_logits(
    model: nn.Module,
    base: Any,
    big: Any,
    mask: Tensor,
    per: Sequence[Sequence[hooks.Edit]],
    forks: Sequence[Sequence[tuple[int, ...]]],
    fork_pos: Sequence[Sequence[int]],
    k: int,
    pad_id: int,
    mem_bytes: int | None,
    max_batch: int,
) -> Tensor:
    """[M, F, P, V] fp32 logits at every member's forks (module docstring, "Forks"): member m (big's row m, job m // k,
    full mask mask[m], edits per[m]) under fork f (forks[m // k][f]) at fork_pos[f], padded to P positions with its
    last. Each fork row runs on its own copy of its member's cache (select), right-padded, in sub-batches within the
    memory left beside the prefix cache and big (an out-of-memory error halves them)."""
    device = hooks.device_of(model)
    M, F, total = int(mask.shape[0]), len(fork_pos), int(mask.shape[1])
    P = max(len(p) for p in fork_pos)
    pos = [tuple(p) + (p[-1],) * (P - len(p)) for p in fork_pos]
    lf = max(len(f) for f in forks[0])
    vocab = _vocab(model)
    row = member_bytes(cache_bytes(big) / M, _largest_layer(big) / M, memory.attn_bytes(model.config, lf, total + lf),
                       lf, _kv_per_token(big, M), _hidden(model), P, vocab)  # fmt: skip
    room = _budget(device, mem_bytes) - cache_bytes(big) - (cache_bytes(base) if base is not None else 0)
    size = max(1, min(max_batch, int(room // max(row, 1))))
    # absolute starts: the fork rows' padding comes after their last token, so counting from the end would miss;
    # an edit whose span ends inside the suffix has nothing to edit here
    member_edits = [[replace(e, start=total + int(e.start)) for e in es  # type: ignore[arg-type]
                     if e.span is None or int(e.start) + int(e.span) > 0] for es in per]  # fmt: skip
    out = torch.empty((M * F, P, vocab), dtype=torch.float32, device=device)
    a = 0
    while a < M * F:
        b = min(M * F, a + size)
        ms, fs = [r // F for r in range(a, b)], [r % F for r in range(a, b)]
        toks = [forks[m // k][f] for m, f in zip(ms, fs, strict=True)]
        width = max(len(t) for t in toks)
        ids = torch.full((b - a, width), pad_id, dtype=torch.long)
        fmask = torch.zeros((b - a, width), dtype=mask.dtype)
        for j, t in enumerate(toks):
            ids[j, : len(t)] = torch.tensor(t)
            fmask[j, : len(t)] = 1
        full = torch.cat([mask[torch.tensor(ms)], fmask], 1).to(device)
        want = torch.tensor([[len(t) + p for p in pos[f]] for t, f in zip(toks, fs, strict=True)])
        keep = torch.unique(want)  # sorted columns of the fork forward
        try:
            fc = select(big, torch.tensor(ms))
            with hooks.hooked(model, _batched([member_edits[m] for m in ms])):
                lg = model(input_ids=ids.to(device), attention_mask=full, position_ids=_position_ids(full)[:, -width:],
                           use_cache=True, logits_to_keep=keep.to(device), **{_cache_kw(model): fc}).logits  # fmt: skip
        except torch.cuda.OutOfMemoryError:
            fc = None
            if b - a == 1:
                raise
            size = max(1, (b - a) // 2)
            torch.cuda.empty_cache()
            continue
        del fc
        at = torch.searchsorted(keep, want).to(device)
        out[a:b] = lg[torch.arange(b - a, device=device)[:, None], at].float()
        del lg
        a = b
    return out.view(M, F, P, vocab)
