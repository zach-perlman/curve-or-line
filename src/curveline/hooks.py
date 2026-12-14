"""Residual reads and edits at decoder-block outputs: the one hook every arm, readout and generation goes through.

Conventions
- Layer l is the output of decoder block l (models.blocks), after Gemma 4's layer_scalar multiply: the point
  output_hidden_states[l + 1] returns.
- Batches are left-padded (pad_left). Positions are absolute indices into the padded batch. A negative position counts
  from the end of the padded prompt, as in Python: with left padding it names the same token in every row whatever its
  padding, so use negative positions when a helper (re)pads the batch (generate.py). The prompt is what the first
  forward under the hooks sees; later forwards (decode steps) only add positions.
- An Edit replaces h with fn(h) at its layer, on its rows, at every position >= start, including positions generated
  later; with `span` set, only at the `span` positions start .. start + span - 1 (span=1: the start token alone, e.g. an
  edit at an earlier source token). fn sees fp32 states [n, d] and its result is cast back to the model's dtype. Padding
  is never edited. With fn the identity, logits are bit-identical (tests/test_hooks.py).
- Forwards that continue from a KV cache (curveline.cache) pass the FULL 2D mask (prefix + new tokens): the first
  hooked forward's mask length is then the whole sequence, so negative starts name the same tokens as in one uncached
  forward, and a block hook that sees only the last s positions knows they are total - s .. total - 1.
- Reads are fp32 copies of the block output after any edit at that layer. Out tensors are on the CPU.
- The model must be called with keyword inputs (forward() and HF generate do): the hooks read the 2D attention mask
  to know which absolute positions a block output holds. Without a mask (HF generate drops an all-ones one) there is
  no padding and each call adds input_ids.shape[1] positions to the previous call's.
- No waits inside a forward: the mask is copied to the CPU once per forward (before any block runs), the edited and
  read positions are worked out there, and the device gathers and scatters by index (the order boolean-mask indexing
  gives), so a hooked layer never synchronises with the GPU. Reads move to the CPU when the hooked block ends.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any

import torch
from torch import Tensor, nn

from curveline.models import blocks, d_model


@dataclass
class Edit:
    layer: int
    fn: Callable[[Tensor], Tensor]  # fp32 hidden states [n, d] at the selected positions -> new states [n, d]
    rows: Tensor | None = None  # batch rows to edit, as indices or a bool mask (None = all)
    start: Tensor | int = 0  # first position to edit, per row ([batch]) or for all; negative = from the prompt's end
    span: Tensor | int | None = None  # positions edited from start, per row or for all (None = every later position)


@dataclass
class Out:
    logits: Tensor  # [batch, vocab] fp32 at the last position ([batch, n, vocab] with logit_pos)
    acts: dict[int, Tensor]  # layer -> [batch, n_read, d] fp32 at the requested positions


@dataclass
class _State:
    mask: Tensor | None = None  # the current forward's attention mask [batch, total]
    host: Tensor | None = None  # the same on the CPU, copied once per forward: the hooks work out edit and read
    # positions there, so a hooked layer never waits for the GPU (no .any() or boolean-mask indexing on the device)
    prompt: int | None = None  # padded prompt length: the first forward's total
    acts: dict[int, Tensor] = field(default_factory=dict)  # on the model's device until the hooked block ends


def pad_left(seqs: Sequence[Sequence[int]], pad_id: int) -> tuple[Tensor, Tensor]:
    """(ids, attention mask) [batch, longest], each sequence right-aligned after pad_id padding."""
    if not seqs or any(len(s) == 0 for s in seqs):
        raise ValueError("pad_left needs at least one sequence and no empty ones")
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, width - len(s) :] = torch.tensor(list(s), dtype=torch.long)
        mask[i, width - len(s) :] = 1
    return ids, mask


def absolute(pos: Tensor, prompt: int) -> Tensor:
    """Positions with negatives counted from the end of a prompt of length `prompt`."""
    return torch.where(pos < 0, pos + prompt, pos)


def _rows(rows: Tensor | None, b: int) -> Tensor:
    """[b] bool on the CPU: the rows an edit covers."""
    keep = torch.zeros(b, dtype=torch.bool)
    if rows is None:
        return keep.fill_(True)
    keep[rows.cpu()] = True
    return keep


def _starts(start: Tensor | int, b: int, prompt: int) -> Tensor:
    s = torch.as_tensor(start, device="cpu").long()
    return absolute(s.expand(b) if s.dim() == 0 else s, prompt)


def _positions(e: Edit, pos: Tensor, b: int, prompt: int) -> Tensor:
    """[b, s] bool on the CPU: the positions `pos` the edit covers in each row (start on, `span` of them when set)."""
    first = _starts(e.start, b, prompt)[:, None]
    sel = pos[None, :] >= first
    if e.span is not None:
        span = torch.as_tensor(e.span, device="cpu").long()
        if bool((span < 1).any()):
            raise ValueError(f"edit at layer {e.layer}: span must be >= 1, got {e.span}")
        sel &= pos[None, :] < first + (span.expand(b) if span.dim() == 0 else span)[:, None]
    return sel


def _on(t: Tensor, device: torch.device) -> Tensor:
    """A CPU index tensor on `device` without waiting for the device (a pageable copy is staged at once)."""
    return t.to(device, non_blocking=True)


def _block_hook(state: _State, layer: int, edits: list[Edit], read_pos: Tensor | None) -> Callable:
    def hook(_module: nn.Module, _args: Any, out: Any) -> Any:
        assert state.host is not None and state.prompt is not None, "call the hooked model itself, not a submodule"
        h = out[0] if isinstance(out, tuple) else out
        b, s, _ = h.shape
        total = state.host.shape[1]
        first = total - s  # absolute position of h[:, 0] (Gemma 4's KV-shared tail may see only the last positions)
        pos = torch.arange(first, total)
        real = state.host[:, first:].bool()
        new = None
        for e in edits:  # positions on the CPU; the device gathers and scatters by index, in boolean-mask order
            sel = real & _rows(e.rows, b)[:, None] & _positions(e, pos, b, state.prompt)
            if not bool(sel.any()):
                continue
            at = tuple(_on(i, h.device) for i in sel.nonzero(as_tuple=True))
            new = h.clone() if new is None else new
            x = new[at].float()
            y = e.fn(x)
            if y.shape != x.shape:
                raise ValueError(f"edit at layer {layer} returned shape {tuple(y.shape)} for input {tuple(x.shape)}")
            new[at] = y.to(h.dtype)
        if read_pos is not None:
            local = absolute(read_pos.cpu(), state.prompt) - first
            if bool((local < 0).any()) or bool((local >= s).any()):
                raise ValueError(f"read positions outside the {s} positions block {layer} computed")
            cur = h if new is None else new
            state.acts[layer] = cur[torch.arange(b, device=h.device)[:, None], _on(local, h.device)].float()
        if new is None:
            return None
        return (new, *out[1:]) if isinstance(out, tuple) else new

    return hook


@contextmanager
def hooked(
    model: nn.Module, edits: Sequence[Edit], read_layers: Sequence[int] = (), read_pos: Tensor | None = None
) -> Iterator[dict[int, Tensor]]:
    """Install the mask pre-hook and one block-output hook per touched layer; yield the reads (filled on forward).
    read_pos: [batch, n_read] positions (negative = from the end of the first hooked forward's mask)."""
    state = _State()
    layers = blocks(model)
    touched = sorted({e.layer for e in edits} | set(read_layers))
    for layer in touched:
        if not 0 <= layer < len(layers):
            raise ValueError(f"layer {layer} outside 0..{len(layers) - 1}")

    def pre(_module: nn.Module, _args: Any, kwargs: dict[str, Any]) -> None:
        mask = kwargs.get("attention_mask")
        if mask is None:  # HF generate drops an all-ones mask: no padding, and this call adds s positions
            x = kwargs.get("input_ids")
            x = kwargs.get("inputs_embeds") if x is None else x
            if x is None:
                raise ValueError("hooks need input_ids (or inputs_embeds) and attention_mask passed by keyword")
            total = x.shape[1] + (0 if state.mask is None else state.mask.shape[1])
            mask = torch.ones((x.shape[0], total), dtype=torch.long, device=x.device)
            state.host = torch.ones((x.shape[0], total), dtype=torch.long)
        elif mask.dim() == 2 and touched:
            state.host = mask.cpu()  # the forward's one wait for the device, before any block runs
        if mask.dim() != 2:
            raise ValueError(f"hooks need a 2D attention_mask, got shape {tuple(mask.shape)}")
        state.mask = mask
        state.prompt = mask.shape[1] if state.prompt is None else state.prompt

    handles = [model.register_forward_pre_hook(pre, with_kwargs=True)]
    for layer in touched:
        hook = _block_hook(state, layer, [e for e in edits if e.layer == layer], read_pos if layer in read_layers else None)  # fmt: skip
        handles.append(layers[layer].register_forward_hook(hook))
    try:
        yield state.acts
    finally:
        for handle in handles:
            handle.remove()
        for layer in list(state.acts):  # the reads to the CPU once, after the forwards (not one wait per layer)
            state.acts[layer] = state.acts[layer].cpu()


_hooked = hooked  # private alias for callers outside this module


@contextmanager
def editing(model: nn.Module, edits: Sequence[Edit]) -> Iterator[None]:
    """Edits active for every forward of `model` inside the block (generate.py runs HF generate in it)."""
    with hooked(model, edits):
        yield


def device_of(model: nn.Module) -> torch.device:
    return model.get_input_embeddings().weight.device  # pyright: ignore[reportCallIssue, reportAttributeAccessIssue]


@torch.no_grad()
def forward(
    model: nn.Module,
    ids: Tensor,
    mask: Tensor,
    *,
    read_layers: Sequence[int] = (),
    read_pos: Tensor | None = None,
    edits: Sequence[Edit] = (),
    logit_pos: Tensor | None = None,
) -> Out:
    """One forward of a left-padded batch with `edits` active. Returns fp32 logits at the last position (or at
    logit_pos [batch, n] / [n]) and the block outputs at read_pos ([batch, n_read] / [n_read]; default: the last
    position) for read_layers. Position ids follow the mask, as HF generate makes them."""
    device = device_of(model)
    ids, mask = ids.to(device), mask.to(device)
    b, total = ids.shape
    if read_layers and read_pos is None:
        read_pos = torch.full((b, 1), -1)
    if read_pos is not None:
        read_pos = read_pos.expand(b, -1) if read_pos.dim() == 1 else read_pos
    want = torch.full((b, 1), total - 1) if logit_pos is None else absolute(logit_pos.long(), total)
    want = (want.expand(b, -1) if want.dim() == 1 else want).contiguous().to(device)
    cols = torch.unique(want)  # a tensor (not an int) also keeps Gemma 4 from slicing its KV-shared tail
    position_ids = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 1)
    with hooked(model, edits, read_layers, read_pos) as acts:
        out = model(input_ids=ids, attention_mask=mask, position_ids=position_ids, logits_to_keep=cols, use_cache=False)
    logits = out.logits.float()[torch.arange(b, device=device)[:, None], torch.searchsorted(cols, want)]
    return Out(logits=(logits if logit_pos is not None else logits[:, 0]).cpu(), acts=dict(acts))


def for_rows(edits: Sequence[Edit], rows: Tensor) -> list[Edit]:
    """Edits over a whole batch restricted to the rows `rows` (indices into that batch), renumbered 0..len(rows) - 1,
    for helpers that run a batch in chunks. Chunks are re-padded, so a positive start (absolute in the original
    padding) is refused: count from the prompt's end instead."""
    out = []
    for e in edits:
        start = e.start[rows] if isinstance(e.start, Tensor) and e.start.dim() > 0 else e.start
        span = e.span[rows] if isinstance(e.span, Tensor) and e.span.dim() > 0 else e.span
        if bool((torch.as_tensor(start) > 0).any()):
            raise ValueError(f"layer {e.layer}: positive start in a re-padded chunk; use negative positions")
        sub = None
        if e.rows is not None:
            members = e.rows.nonzero().flatten() if e.rows.dtype == torch.bool else e.rows
            sub = torch.isin(rows, members.to(rows.device)).nonzero().flatten()
            if len(sub) == 0:
                continue
        out.append(replace(e, rows=sub, start=start, span=span))
    return out


def self_test(model: nn.Module, ids: Tensor, mask: Tensor, layer: int, seed: int = 0) -> dict[str, Any]:
    """Hook checks for a run's sanity gate on the real model: an identity edit leaves the logits bit-identical, and a
    target written at `layer` (all real positions) is read back exactly there and moves the logits."""
    clean = forward(model, ids, mask)
    same = forward(model, ids, mask, edits=[Edit(layer, lambda h: h)])
    dtype = next(model.parameters()).dtype
    g = torch.Generator().manual_seed(seed)
    target = torch.randn(d_model(model), generator=g).to(dtype).float()  # representable in the model's dtype
    edit = Edit(layer, lambda h: target.to(h.device).expand_as(h).clone())
    hit = forward(model, ids, mask, read_layers=[layer], edits=[edit])
    identity = float((same.logits - clean.logits).abs().max())
    err = float((hit.acts[layer][:, 0] - target).abs().max())
    shift = float((hit.logits - clean.logits).abs().max())
    return {
        "passed": identity == 0.0 and err == 0.0 and shift > 0.0,
        "identity_max_abs_diff": identity,
        "injection_max_abs_err": err,
        "injection_max_logit_shift": shift,
        "layer": layer,
    }
