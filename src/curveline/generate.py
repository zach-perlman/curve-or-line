"""Batched readouts and generation with edits active, through the same block-output hooks as hooks.forward.

Conventions
- Prompts are token-id lists (chat.encode) or strings; strings need `bos` (the ModelSpec's spec.bos: exactly one BOS
  first, none inside, as chat.encode), never the tokenizer's own habit (Gemma 4's tokenizer adds no BOS with
  add_special_tokens, while the model needs one). Pass ids when positions matter: then they are yours.
- Each chunk of `bs` rows is left-padded on its own, so edits for chunks count positions from the prompt's end
  (negative starts; hooks module docstring).
- Generation is plain greedy (temperature 0) or plain temperature sampling: the checkpoint's sampling defaults
  (top-k, top-p, min-p, penalties, suppressed tokens) are not used, only its EOS ids. transformers fills every field
  a GenerationConfig leaves None from model.generation_config, so generate runs against a bare one holding only the
  checkpoint's special-token ids (restored afterwards). Stop strings are cut from the output, as vLLM does.
- The KV cache is always dynamic: a checkpoint's generation_config.cache_implementation ("static", "sliding_window")
  is overridden, because static caches break under the block-output hooks and left-padded chunks.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from curveline import chat, hooks
from curveline.hooks import Edit

Prompt = str | Sequence[int]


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
) -> list[list[Tensor]]:
    """generate's engine: the new token ids per prompt ([len(texts)][n] tensors, padding after EOS included)."""
    from transformers import GenerationConfig

    if temperature < 0 or (temperature == 0 and n > 1):
        raise ValueError(f"need temperature > 0 for n > 1 samples (greedy repeats itself), got {temperature}, n={n}")
    seqs = encode_all(tok, texts, bos)
    order = [i for i in range(len(seqs)) for _ in range(n)]
    sample = temperature > 0
    config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=sample,
        **({"temperature": temperature, "top_k": 0, "top_p": 1.0} if sample else {}),
        pad_token_id=_pad_id(tok),
        eos_token_id=model.generation_config.eos_token_id or tok.eos_token_id,  # pyright: ignore[reportAttributeAccessIssue]
        stop_strings=list(stop) or None,
        cache_implementation="dynamic",  # set, so the checkpoint's own (e.g. "static") cannot fill it in
    )
    device = hooks.device_of(model)
    torch.manual_seed(seed)
    outs: list[list[Tensor]] = [[] for _ in seqs]
    own = model.generation_config
    # nothing of the checkpoint's left to fill unset fields (docstring); setattr: nn.Module's typed __setattr__ only
    # takes tensors and modules, but the model keeps its generation config as a plain attribute
    bare = GenerationConfig(
        **{k: getattr(own, k) for k in ("bos_token_id", "eos_token_id", "pad_token_id", "decoder_start_token_id")}
    )
    setattr(model, "generation_config", bare)  # noqa: B010
    try:
        for c in range(0, len(order), bs):
            rows = torch.tensor(order[c : c + bs])
            ids, mask = hooks.pad_left([seqs[i] for i in rows.tolist()], _pad_id(tok))
            with hooks.editing(model, edits_for(rows) if edits_for else ()):
                seq = model.generate(  # pyright: ignore[reportCallIssue]
                    input_ids=ids.to(device),
                    attention_mask=mask.to(device),
                    generation_config=config,
                    tokenizer=tok if stop else None,
                )
            for i, new in zip(rows.tolist(), seq[:, ids.shape[1] :], strict=True):
                outs[i].append(new.cpu())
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
) -> list[list[str]]:
    """n continuations per prompt ([len(texts)][n] strings), edits active on prompt and generated positions. Rows are
    the prompts repeated n times; edits_for(rows) gets each chunk's rows as indices into `texts` and returns that
    chunk's edits (rows/start relative to the chunk). Sampling is seeded once (torch.manual_seed(seed)): repeatable
    for a fixed seed, bs and machine."""
    new = _new_ids(model, tok, texts, max_new_tokens=max_new_tokens, temperature=temperature, n=n, seed=seed,
                   edits_for=edits_for, bs=bs, stop=stop, bos=bos)  # fmt: skip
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
) -> list[list[list[int]]]:
    """generate's continuations as token ids ([len(texts)][n] lists), cut before the first id in `end` (EOS and
    end-of-turn ids: readouts.end_ids) or the EOS ids generation stops at (HF pads after them), so special tokens (a
    tool-call start) survive, unlike decoded text with skip_special_tokens. Teacher-forced collateral KL and the
    day-1 sampled check read these."""
    eos: Any = model.generation_config.eos_token_id or tok.eos_token_id  # pyright: ignore[reportAttributeAccessIssue]
    eos_ids = [x for x in (eos if isinstance(eos, (list, tuple)) else [eos]) if x is not None]
    stops = {int(x) for x in [*end, *eos_ids]}
    new = _new_ids(model, tok, texts, max_new_tokens=max_new_tokens, temperature=temperature, n=n, seed=seed,
                   edits_for=edits_for, bs=bs, stop=(), bos=bos)  # fmt: skip
    out: list[list[list[int]]] = []
    for row in new:
        cut = []
        for x in row:
            ids = [int(t) for t in x.tolist()]
            k = next((j for j, t in enumerate(ids) if t in stops), len(ids))
            cut.append(ids[:k])
        out.append(cut)
    return out
