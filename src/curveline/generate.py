"""Batched readouts and generation with edits active, through the same block-output hooks as hooks.forward.

Conventions
- Prompts are token-id lists (chat.encode) or strings; strings need `bos` (the ModelSpec's spec.bos: exactly one BOS
  first, none inside, as chat.encode), never the tokenizer's own habit (Gemma 4's tokenizer adds no BOS with
  add_special_tokens, while the model needs one). Pass ids when positions matter: then they are yours.
- Each chunk of `bs` rows is left-padded on its own, so edits for chunks count positions from the prompt's end
  (negative starts; hooks module docstring).
- Generation is plain greedy (temperature 0) or plain temperature sampling: the checkpoint's sampling defaults
  (top-k, top-p, min-p, penalties, suppressed tokens) are not used, only its EOS ids. top_p, top_k and
  presence_penalty are off unless passed (the day-1 sampling check's model-card settings); the presence penalty, as
  vLLM's, subtracts its value from the logit of every token already in the generated reply (not the prompt), before
  the temperature, top-k and top-p. transformers fills every field
  a GenerationConfig leaves None from model.generation_config, so generate runs against a bare one holding only the
  checkpoint's special-token ids (restored afterwards). Stop strings are cut from the output, as vLLM does.
- The KV cache is always dynamic: a checkpoint's generation_config.cache_implementation ("static", "sliding_window")
  is overridden, because static caches break under the block-output hooks and left-padded chunks.
- Prompt sharing (share=True): a chunk whose rows repeat a prompt (a prompt under several edit conditions, n samples)
  prefills each distinct prompt once, up to the first position any of the chunk's edits touches (cache.prefill, no
  hooks), copies that cache to the chunk's rows (cache.select) and generates from there with the edits on: the edited
  positions and everything after them run per row, as before. The prefix and the rest then run through different
  kernels (cache module docstring), so the numbers match the unshared path to rounding, not bit for bit; the sampling
  draws come in the same order, so a fixed seed gives the same samples unless rounding moves a draw across a token
  boundary. Order rows so that repeats of a prompt share chunks (descriptive.steered_generation: row-major).
- Batch size: bs, lowered to what memory.generate_row_bytes (the longest prompt + max_new_tokens) says the budget
  holds (memory.budget; the GPU only), logged when lowered. The chunks set which draws each row gets, so sampling
  repeats for a fixed seed, bs, budget (the job's gpu_gb) and machine. A CUDA out-of-memory error halves the batch
  and retries the chunk from the same RNG state (memory.chunks); later chunks stay at the halved size, so after an
  OOM the draws differ from a run without one (same distribution).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from curveline import cache, chat, hooks, memory
from curveline.hooks import Edit

Prompt = str | Sequence[int]
log = logging.getLogger("curveline.generate")


def encode_all(tok: Any, prompts: Sequence[Prompt], bos: bool | None = None) -> list[list[int]]:
    """Token ids per prompt: ids pass through; text as chat.encode with spec.bos = `bos`, which text requires."""
    if bos is None and any(isinstance(p, str) for p in prompts):
        raise ValueError("text prompts need bos= (the model's spec.bos), not the tokenizer's habit")
    return [chat.encode_with_offsets(tok, p, bool(bos))[0] if isinstance(p, str) else list(p) for p in prompts]


def _pad_id(tok: Any) -> int:
    return tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id


def _chunk_edits(edits: Sequence[Edit] | Callable[[Tensor], Sequence[Edit]], rows: Tensor) -> Sequence[Edit]:
    return edits(rows) if callable(edits) else hooks.for_rows(edits, rows)


def next_token_probs(
    model: nn.Module,
    tok: Any,
    batch_texts: Sequence[Prompt],
    candidates: dict[str, list[int]],
    *,
    edits: Sequence[Edit] | Callable[[Tensor], Sequence[Edit]] = (),
    bs: int = 8,
    bos: bool | None = None,
) -> np.ndarray:
    """[n, len(candidates)] probability of each candidate token set (summed over its distinct ids) at the next
    position. `edits` cover the whole batch (hooks.for_rows splits them) or are a function of the chunk's rows; `bos`
    for text prompts (encode_all)."""
    sets = [sorted(set(ids)) for ids in candidates.values()]
    if any(not s for s in sets):
        raise ValueError(f"empty candidate set in {list(candidates)}")
    seqs = encode_all(tok, batch_texts, bos)
    out = np.zeros((len(seqs), len(sets)))
    for c in range(0, len(seqs), bs):
        rows = torch.arange(c, min(c + bs, len(seqs)))
        ids, mask = hooks.pad_left([seqs[i] for i in rows.tolist()], _pad_id(tok))
        probs = hooks.forward(model, ids, mask, edits=_chunk_edits(edits, rows)).logits.softmax(-1)
        for j, s in enumerate(sets):
            out[rows.numpy(), j] = probs[:, s].sum(-1).double().numpy()
    return out


def token_probs_at(
    model: nn.Module,
    tok: Any,
    batch_texts: Sequence[Prompt],
    reads: Sequence[tuple[int, dict[str, list[int]]]],
    *,
    edits: Sequence[Edit] | Callable[[Tensor], Sequence[Edit]] = (),
    bs: int = 8,
    bos: bool | None = None,
) -> list[np.ndarray]:
    """next_token_probs at several positions of ONE forward: reads = [(position, candidates), ...] with positions
    negative (from each prompt's end); returns [n, len(candidates)] per read. A readout that appends tokens (a tool
    name after the call, a second digit) reads the prompt's last position and the appended ones in one pass."""
    sets = [[sorted(set(ids)) for ids in cands.values()] for _, cands in reads]
    if any(not s for ss in sets for s in ss):
        raise ValueError("empty candidate set")
    seqs = encode_all(tok, batch_texts, bos)
    outs = [np.zeros((len(seqs), len(ss))) for ss in sets]
    pos = torch.tensor([p for p, _ in reads])
    for c in range(0, len(seqs), bs):
        rows = torch.arange(c, min(c + bs, len(seqs)))
        ids, mask = hooks.pad_left([seqs[i] for i in rows.tolist()], _pad_id(tok))
        probs = hooks.forward(model, ids, mask, edits=_chunk_edits(edits, rows), logit_pos=pos).logits.softmax(-1)
        for r, ss in enumerate(sets):
            for j, s in enumerate(ss):
                outs[r][rows.numpy(), j] = probs[:, r, s].sum(-1).double().numpy()
    return outs


def _cut(text: str, stop: Sequence[str]) -> str:
    hits = [i for i in (text.find(s) for s in stop) if i >= 0]
    return text[: min(hits)] if hits else text


def _need(edits: Sequence[Edit], b: int, width: int) -> int:
    """Positions from the end of a padded chunk (width columns) that some edit touches: the suffix every row must
    recompute under its edits; the shared prefix before it is unedited for every row. At least 1."""
    need = 1
    for e in edits:
        rows = torch.zeros(b, dtype=torch.bool)
        rows[e.rows if e.rows is not None else slice(None)] = True
        if not bool(rows.any()):
            continue
        start = torch.as_tensor(e.start).long()
        start = (start.expand(b) if start.dim() == 0 else start)[rows]
        need = max(need, width - int(hooks.absolute(start, width).min()))
    return need


def _rng_state() -> tuple[Tensor, list[Tensor] | None]:
    return torch.random.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None


def _set_rng_state(state: tuple[Tensor, list[Tensor] | None]) -> None:
    torch.random.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state_all(state[1])


class PresencePenalty:
    """A logits processor: subtract `penalty` from the logit of each token already generated after the first `start`
    columns (the padded prompt), as vLLM's presence_penalty (output tokens only)."""

    def __init__(self, penalty: float, start: int) -> None:
        self.penalty, self.start = float(penalty), int(start)

    def __call__(self, input_ids: Tensor, scores: Tensor) -> Tensor:
        out = input_ids[:, self.start :]
        if not self.penalty or out.shape[1] == 0:
            return scores
        seen = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, out.to(scores.device), True)
        return scores - self.penalty * seen.to(scores.dtype)


@torch.no_grad()
def _new_ids(
    model: nn.Module,
    tok: Any,
    texts: Sequence[Prompt],
    *,
    max_new_tokens: int,
    temperature: float,
    n: int,
    seed: int,
    edits_for: Callable[[Tensor], Sequence[Edit]] | None,
    bs: int,
    stop: Sequence[str],
    bos: bool | None,
    share: bool = True,
    mem_bytes: int | None = None,
    top_p: float = 1.0,
    top_k: int = 0,
    presence_penalty: float = 0.0,
) -> list[list[Tensor]]:
    """generate's engine: the new token ids per prompt ([len(texts)][n] tensors, padding after EOS included)."""
    from transformers import GenerationConfig, LogitsProcessorList

    if temperature < 0 or (temperature == 0 and n > 1):
        raise ValueError(f"need temperature > 0 for n > 1 samples (greedy repeats itself), got {temperature}, n={n}")
    seqs = encode_all(tok, texts, bos)
    order = [i for i in range(len(seqs)) for _ in range(n)]
    sample = temperature > 0
    if not sample and (top_p < 1.0 or top_k or presence_penalty):
        raise ValueError("top_p, top_k and presence_penalty need temperature > 0 (sampling)")
    kw: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": sample,
        **({"temperature": temperature, "top_k": int(top_k), "top_p": float(top_p)} if sample else {}),
        "pad_token_id": _pad_id(tok),
        "eos_token_id": model.generation_config.eos_token_id or tok.eos_token_id,  # pyright: ignore[reportAttributeAccessIssue]
        "stop_strings": list(stop) or None,
    }
    config = GenerationConfig(**kw, cache_implementation="dynamic")  # set, so the checkpoint's own cannot fill it in
    with_cache = GenerationConfig(**kw)  # a prefilled cache passed in: generate refuses a cache_implementation too
    device = hooks.device_of(model)
    longest = max((len(s) for s in seqs), default=1)
    cfg = getattr(model, "config", None)
    limit = memory.budget(device, mem_bytes)
    size = bs if cfg is None else memory.fit(memory.generate_row_bytes(cfg, longest, max_new_tokens), limit, bs)
    if size < bs:
        log.info(f"generate: batch {size} instead of {bs} (memory.generate_row_bytes at {longest} + {max_new_tokens} "
                 f"tokens within {limit} bytes)")  # fmt: skip
    torch.manual_seed(seed)
    outs: list[list[Tensor]] = [[] for _ in seqs]
    own = model.generation_config
    # nothing of the checkpoint's left to fill unset fields (docstring); setattr: nn.Module's typed __setattr__ only
    # takes tensors and modules, but the model keeps its generation config as a plain attribute
    bare = GenerationConfig(
        **{k: getattr(own, k) for k in ("bos_token_id", "eos_token_id", "pad_token_id", "decoder_start_token_id")}
    )

    def run(a: int, b: int) -> None:
        rows = torch.tensor(order[a:b])
        ids, mask = hooks.pad_left([seqs[i] for i in rows.tolist()], _pad_id(tok))
        edits = list(edits_for(rows)) if edits_for else []
        extra: dict[str, Any] = {"generation_config": config}
        procs = LogitsProcessorList([PresencePenalty(presence_penalty, ids.shape[1])] if presence_penalty else [])
        key: dict[tuple[int, ...], int] = {}
        src = [key.setdefault(tuple(seqs[i]), len(key)) for i in rows.tolist()]
        need = _need(edits, len(src), ids.shape[1])
        if share and len(key) < len(src) and need < min(len(seqs[i]) for i in rows.tolist()):
            first = [src.index(u) for u in range(len(key))]  # each distinct prompt once, padded as in the chunk
            base = cache.prefill(model, ids[first, :-need], mask[first, :-need])
            extra = {"generation_config": with_cache, "cache": cache.select(base, torch.tensor(src))}
            del base
        with hooks.editing(model, edits):
            seq = model.generate(  # pyright: ignore[reportCallIssue]
                input_ids=ids.to(device), attention_mask=mask.to(device), tokenizer=tok if stop else None,
                logits_processor=procs, **extra,
            )  # fmt: skip
        for i, new in zip(rows.tolist(), seq[:, ids.shape[1] :], strict=True):
            outs[i].append(new.cpu())

    state: list[Any] = [None, None]  # (chunk start, RNG state there): an OOM retry draws from the same state

    def guarded(a: int, b: int) -> None:
        if state[0] != a:
            state[:] = [a, _rng_state()]
        else:
            _set_rng_state(state[1])
        run(a, b)

    setattr(model, "generation_config", bare)  # noqa: B010
    try:
        memory.chunks(len(order), lambda _: size, guarded)
    finally:
        model.generation_config = own
    return outs


def generate(
    model: nn.Module,
    tok: Any,
    texts: Sequence[Prompt],
    *,
    max_new_tokens: int,
    temperature: float = 0.0,
    n: int = 1,
    seed: int = 0,
    edits_for: Callable[[Tensor], Sequence[Edit]] | None = None,
    bs: int = 8,
    stop: Sequence[str] = (),
    bos: bool | None = None,
    share: bool = True,
    top_p: float = 1.0,
    top_k: int = 0,
    presence_penalty: float = 0.0,
) -> list[list[str]]:
    """n continuations per prompt ([len(texts)][n] strings), edits active on prompt and generated positions. Rows are
    the prompts repeated n times; edits_for(rows) gets each chunk's rows as indices into `texts` and returns that
    chunk's edits (rows/start relative to the chunk). Sampling is seeded once (torch.manual_seed(seed)): repeatable
    for a fixed seed, bs, memory budget and machine (module docstring). share: prompt sharing (module docstring).
    top_p, top_k, presence_penalty: off by default (module docstring)."""
    new = _new_ids(model, tok, texts, max_new_tokens=max_new_tokens, temperature=temperature, n=n, seed=seed,
                   edits_for=edits_for, bs=bs, stop=stop, bos=bos, share=share, top_p=top_p, top_k=top_k,
                   presence_penalty=presence_penalty)  # fmt: skip
    return [[_cut(tok.decode(x, skip_special_tokens=True), stop) for x in row] for row in new]


def generate_ids(
    model: nn.Module,
    tok: Any,
    texts: Sequence[Prompt],
    *,
    max_new_tokens: int,
    end: Sequence[int] = (),
    temperature: float = 0.0,
    n: int = 1,
    seed: int = 0,
    edits_for: Callable[[Tensor], Sequence[Edit]] | None = None,
    bs: int = 8,
    bos: bool | None = None,
    share: bool = True,
    top_p: float = 1.0,
    top_k: int = 0,
    presence_penalty: float = 0.0,
) -> list[list[list[int]]]:
    """generate's continuations as token ids ([len(texts)][n] lists), cut before the first id in `end` (EOS and
    end-of-turn ids: readouts.end_ids) or the EOS ids generation stops at (HF pads after them), so special tokens (a
    tool-call start) survive, unlike decoded text with skip_special_tokens. Teacher-forced collateral KL and the
    day-1 sampled check read these. top_p, top_k, presence_penalty: as generate."""
    eos: Any = model.generation_config.eos_token_id or tok.eos_token_id  # pyright: ignore[reportAttributeAccessIssue]
    eos_ids = [x for x in (eos if isinstance(eos, (list, tuple)) else [eos]) if x is not None]
    stops = {int(x) for x in [*end, *eos_ids]}
    new = _new_ids(model, tok, texts, max_new_tokens=max_new_tokens, temperature=temperature, n=n, seed=seed,
                   edits_for=edits_for, bs=bs, stop=(), bos=bos, share=share, top_p=top_p, top_k=top_k,
                   presence_penalty=presence_penalty)  # fmt: skip
    out: list[list[list[int]]] = []
    for row in new:
        cut = []
        for x in row:
            ids = [int(t) for t in x.tolist()]
            k = next((j for j, t in enumerate(ids) if t in stops), len(ids))
            cut.append(ids[:k])
        out.append(cut)
    return out
