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
"""

from __future__ import annotations

import copy
import inspect
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from curveline import hooks, memory

__all__ = ["Chunk", "Cond", "Job", "cache_bytes", "expand", "member_bytes", "prefill", "run", "select", "step"]

# bytes per logit entry and member: the step's fp32 logits (4), measure_many's softmax (4) and Chunk.kl's fp64
# log-softmax, exp, difference and product alive together (4 x 8); the bf16 output is freed when step returns
KL_LOGIT_BYTES = 40


@dataclass(frozen=True)
class Job:
    ids: Sequence[int]
    suffix: int = 1
    logit_pos: tuple[int, ...] = (-1,)
    read_pos: tuple[int, ...] | None = None  # where read_layers are read (negative, inside the suffix); None: run's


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
    """Job indices per prefill group: same (suffix, logit_pos, read_pos, whether there is a prefix), by prefix
    length; long prefixes alone."""
    keyed: dict[tuple, list[int]] = {}
    for i, j in enumerate(jobs):
        keyed.setdefault((j.suffix, tuple(j.logit_pos), read_pos[i], len(j.ids) == j.suffix), []).append(i)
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
        base = prefill(model, ids[:, :-s], mask[:, :-s]) if ids.shape[1] > s else None
        if base is None:  # no prefix (an edit at the first token): nothing to share, one condition per forward
            k_max = 1
        else:  # per member (member_bytes); the prefix cache itself stays while its copies run; an OOM halves
            # the batch and retries
            row = cache_bytes(base) / R
            per_member = member_bytes(row, _largest_layer(base) / R, memory.attn_bytes(model.config, s, ids.shape[1]),
                                      s, _kv_per_token(base, R), hidden, len(cols), vocab)  # fmt: skip
            room = _budget(device, mem_bytes) - R * row
            members = max(2 * R, min(max_batch, int(room // max(per_member, 1))))
            k_max = max(1, members // R - 1)
        c0 = 0
        while c0 < max(len(conds), 1):
            cs = list(range(c0, min(len(conds), c0 + k_max)))
            k = len(cs) + 1  # members per job: clean first, then the conditions
            per: list[list[hooks.Edit]] = []
            for i in group:
                per.append([])
                per += [_member_edits(conds[c](i) if conds[c] is not None else None, s) for c in cs]  # type: ignore[misc]
            try:
                big = expand(base, k) if base is not None else _empty(model)
                logits, acts = step(model, big, ids[:, -s:].repeat_interleave(k, 0), mask.repeat_interleave(k, 0),
                                    edits=_batched(per), cols=cols, read_layers=read_layers, read_pos=rp)  # fmt: skip
            except torch.cuda.OutOfMemoryError:
                big = None
                if k_max == 1:
                    raise
                k_max = max(1, k_max // 2)  # the estimate was off: half the conditions per forward, same chunk again
                torch.cuda.empty_cache()
                continue
            del big
            c0 += max(len(cs), 1)
            logits = logits.view(R, k, len(cols), -1)
            shaped = {ly: a.view(R, k, *a.shape[1:]) for ly, a in acts.items()}
            yield Chunk(
                jobs=np.array(group),
                conds=np.array(cs, dtype=int),
                logits=logits[:, 1:],
                clean=logits[:, 0],
                acts={ly: a[:, 1:] for ly, a in shaped.items()},
                clean_acts={ly: a[:, 0] for ly, a in shaped.items()},
            )
        del base
