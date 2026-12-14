"""Batch sizes from the memory budget: bytes per row of a plain forward, a generation and its KV cache, from the
model config; the budget a batch may use; halve-on-out-of-memory chunking. cache.py sizes its members from the
measured prefix cache instead (cache.run), with the same transient terms.

Conventions
- Bytes are per batch row, estimates on the high side: a batch that fits the estimate should fit the card; one that
  does not fit anyway halves and retries (chunks). The day-1 memory probe (day1_checks.memory_probe) measures the real
  peaks against these numbers on the box.
- Attention transients: with an attention mask (every left-padded batch) and more than one query position,
  transformers repeats each layer's keys and values to every query head (sdpa_attention.repeat_kv; a single query
  position packs the heads instead). Layers whose head_dim exceeds SDPA_FLASH_MAX (Gemma 4's global layers: 512) may
  fall back to the math kernel, which materialises heads x queries x keys scores (MATH_ATTN_BYTES per score: the bf16
  scores, the masked copy and the softmax), one layer at a time. Eager attention (Gemma 2, for its softcap:
  models.py) always materialises them, at EAGER_ATTN_BYTES per score (bf16 scores, the softcapped and masked copies,
  the fp32 softmax and its bf16 cast).
- Activations: ACT_PER_HIDDEN bytes per token per hidden unit for one block's MLP and residual transients (the gated
  MLP's up / gate / product at ~3.4x hidden in bf16, the residual and norms), as cache.py has always counted them.
- Gated-DeltaNet recurrent states are counted in fp32 (they are accumulated in fp32), conv states in the model dtype;
  Ling's Kimi Delta Attention layers the same (its config names one head count and head size for keys and values).
- Multi-head latent attention (Ling's full-attention layers: config kv_lora_rank) caches the latent, kv_lora_rank +
  qk_rope_head_dim values per token, and every forward expands it to all heads' keys and values over every key
  (transformers' BailingHybridAttention.expand_kv: the kv_b_proj output and the concatenated keys, one layer at a
  time), counted as that layer's attention transient.
- The budget (budget()): mem_bytes if given; on the GPU 85% of the job's room under its declared gpu_gb (gpu.room_gb),
  else of the card's free memory plus torch's unused reserve; None on the CPU (no cap: CPU passes keep their bs).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

__all__ = [
    "ACT_PER_HIDDEN",
    "EAGER_ATTN_BYTES",
    "MATH_ATTN_BYTES",
    "SDPA_FLASH_MAX",
    "attn_bytes",
    "budget",
    "chunks",
    "forward_row_bytes",
    "generate_row_bytes",
    "kv_bytes",
    "patch_bytes",
    "suffix_member_bytes",
    "text_config",
]

ACT_PER_HIDDEN = 40  # bytes per token per hidden unit: one block's activations at a time
MATH_ATTN_BYTES = 6  # bytes per attention score on the math kernel: bf16 scores, masked copy, softmax
SDPA_FLASH_MAX = 256  # transformers sends GQA to SDPA's fused kernels only up to this head_dim (use_gqa_in_sdpa)
EAGER_ATTN_BYTES = 12  # per score under eager attention: bf16 scores, softcapped and masked copies, fp32 softmax, cast
FORWARD_LOGIT_BYTES = 10  # per logit kept by hooks.forward on the GPU: bf16 output, fp32 copy, gathered copy
SAMPLE_LOGIT_BYTES = 16  # per vocab entry and row in generate: fp32 logits, processed scores, softmax probabilities
BUDGET_SHARE = 0.85  # of the room a batch may plan for; the rest absorbs allocator fragmentation and small tensors


def text_config(cfg: Any) -> Any:
    """The decoder's config (a multimodal config's text_config)."""
    return cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg


def _layers(t: Any) -> list[tuple[str, int, int]]:
    """(kind, key/value heads, head_dim) per layer. Configs with per-layer values (Gemma 4: global layers have their
    own head_dim and key/value heads; transformers refuses the global attribute there) are read layer by layer."""
    kinds = list(getattr(t, "layer_types", None) or ["full_attention"] * int(t.num_hidden_layers))
    per = getattr(t, "per_layer_config", None)
    out = []
    for i, kind in enumerate(kinds):
        c = per[i] if per is not None else t
        kv = int(getattr(c, "num_key_value_heads", None) or t.num_attention_heads)
        hd = int(getattr(c, "head_dim", None) or t.hidden_size // t.num_attention_heads)
        if per is None and kind != "sliding_attention":  # flat configs that name the global layers' shape apart
            kv = int(getattr(t, "num_global_key_value_heads", None) or kv)
            hd = int(getattr(t, "global_head_dim", None) or hd)
        out.append((kind, kv, hd))
    return out


def _stored(t: Any) -> list[tuple[str, int, int]]:
    """The layers that store a cache: all but a KV-shared tail (Gemma 4's num_kv_shared_layers)."""
    layers = _layers(t)
    return layers[: len(layers) - int(getattr(t, "num_kv_shared_layers", None) or 0)]


def _linear(t: Any) -> tuple[int, int, int, int]:
    """(key heads, value heads, key head size, value head size) of a linear-attention layer: Qwen's gated DeltaNet
    names each; Ling's Kimi Delta Attention one count and one size for both (linear_num_heads, linear_head_dim)."""

    def get(name: str, common: str) -> int:
        return int(getattr(t, name, None) or getattr(t, common))

    return (get("linear_num_key_heads", "linear_num_heads"), get("linear_num_value_heads", "linear_num_heads"),
            get("linear_key_head_dim", "linear_head_dim"), get("linear_value_head_dim", "linear_head_dim"))  # fmt: skip


def _token_kv(t: Any, kv: int, hd: int, dtype_bytes: int) -> int:
    """Cache bytes per token of one attention layer: keys and values, or MLA's latent (module docstring)."""
    if getattr(t, "kv_lora_rank", None):
        return int((t.kv_lora_rank + t.qk_rope_head_dim) * dtype_bytes)
    return 2 * kv * hd * dtype_bytes


def _layer_kv(cfg: Any, tokens: int, dtype_bytes: int = 2) -> list[float]:
    """One row's cache bytes per stored layer after `tokens` tokens (kv_bytes' rules)."""
    t = text_config(cfg)
    shared = int(getattr(t, "num_kv_shared_layers", None) or 0)
    window = (getattr(t, "sliding_window", None) or tokens) if not shared else tokens
    out = []
    for kind, kv, hd in _stored(t):
        if kind == "linear_attention":
            nk, nv, dk, dv = _linear(t)
            conv = nk * dk + nk * dk + nv * dv  # the short convolution runs over the queries, keys and values
            out.append(float(nv * dk * dv * 4 + conv * t.linear_conv_kernel_dim * dtype_bytes))
        else:
            stored = min(tokens, window) if kind == "sliding_attention" else tokens
            out.append(float(_token_kv(t, kv, hd, dtype_bytes) * stored))
    return out


def kv_bytes(cfg: Any, tokens: int, dtype_bytes: int = 2) -> float:
    """Bytes of one row's cache after `tokens` tokens: keys and values of every attention layer (sliding layers keep
    at most sliding_window tokens), gated-DeltaNet recurrent (fp32) and conv states. A KV-shared tail (Gemma 4's
    num_kv_shared_layers) stores nothing, and then every sliding layer is counted at full length (the layers it
    shares from keep it)."""
    total = 0.0
    for x in _layer_kv(cfg, tokens, dtype_bytes):
        total += x
    return total


def suffix_member_bytes(cfg: Any, prefix: int, suffix: int, n_logits: int = 1, dtype_bytes: int = 2) -> float:
    """cache.member_bytes from the config alone, before any prefill: one member of a cached batch whose rows share a
    `prefix`-token cache and recompute a `suffix`-token suffix (an edit from the anchor: companion renderings and
    anchor reads recompute the anchor-to-end span, not 1, so fewer conditions fit a forward). Its copy of the prefix
    cache (kv_bytes), the largest stored layer's transient copy, the worst attention transient of the suffix's queries
    over every key (attn_bytes, as cache.run counts it), the suffix's own keys / values (the stored attention layers'
    bytes per token) and activations, its logits. On the tiny models in fp32 it equals the terms cache.run measures
    (tests); pipeline.companion_cost reports it per companion."""
    from curveline import cache  # cache imports this module

    t = text_config(cfg)
    per = _layer_kv(cfg, prefix, dtype_bytes)
    attention = [(kv, hd) for kind, kv, hd in _stored(t) if kind != "linear_attention"]
    kv_token = float(sum(_token_kv(t, kv, hd, dtype_bytes) for kv, hd in attention))
    attn = attn_bytes(cfg, suffix, prefix + suffix)
    return cache.member_bytes(sum(per), max(per, default=0.0), attn, suffix, kv_token, int(t.hidden_size), n_logits,
                              int(t.vocab_size))  # fmt: skip


def attn_bytes(cfg: Any, queries: int, keys: int, dtype_bytes: int = 2) -> float:
    """The largest one-layer attention transient of one row: keys and values repeated to every query head (more than
    one query position) plus the math kernel's scores (head_dim > SDPA_FLASH_MAX; every layer under eager attention,
    EAGER_ATTN_BYTES each), on the worst attention layer; for MLA (kv_lora_rank), the latent's expansion to every
    head's keys and values over every key instead of a repeat. Sliding layers are counted over every key (the math
    kernel masks a full score matrix)."""
    t = text_config(cfg)
    heads = int(t.num_attention_heads)
    eager = "eager" in (getattr(cfg, "_attn_implementation", None), getattr(t, "_attn_implementation", None))
    mla = 0.0
    if getattr(t, "kv_lora_rank", None):  # kv_b_proj's keys-and-values output plus the concatenated keys
        mla = heads * (2 * t.qk_nope_head_dim + t.v_head_dim + t.qk_rope_head_dim) * keys * dtype_bytes
    worst = 0.0
    for kind, kv, hd in set(_layers(t)):
        if kind == "linear_attention":
            continue
        rep = mla or (2 * heads * hd * keys * dtype_bytes if queries > 1 and heads > kv else 0.0)
        score = EAGER_ATTN_BYTES if eager else MATH_ATTN_BYTES if hd > SDPA_FLASH_MAX else 0.0
        math = heads * queries * keys * score
        worst = max(worst, rep + math)
    return worst


def forward_row_bytes(cfg: Any, tokens: int, n_logits: int = 1) -> float:
    """Peak bytes of one row in a whole-prompt forward without a cache (hooks.forward): one block's activations, the
    worst layer's attention transient and the kept logits."""
    t = text_config(cfg)
    act = tokens * ACT_PER_HIDDEN * int(t.hidden_size)
    return act + attn_bytes(cfg, tokens, tokens) + n_logits * int(t.vocab_size) * FORWARD_LOGIT_BYTES


def generate_row_bytes(cfg: Any, prompt: int, new: int) -> float:
    """Peak bytes of one row in generate: its cache at prompt + new tokens, its prefill's transients (as if each row
    prefilled alone: the prefix-shared path prefills fewer rows, so this is high) and the sampling copies of its
    logits."""
    t = text_config(cfg)
    return kv_bytes(cfg, prompt + new) + forward_row_bytes(cfg, prompt) + int(t.vocab_size) * SAMPLE_LOGIT_BYTES


def budget(device: torch.device, mem_bytes: int | None = None) -> int | None:
    """Bytes the next batch may plan for (module docstring); None on the CPU."""
    if mem_bytes is not None:
        return int(mem_bytes)
    if device.type != "cuda":
        return None
    from curveline import gpu

    room = gpu.room_gb()
    if room is not None:
        return int(BUDGET_SHARE * room * 2**30)
    idle = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return int(BUDGET_SHARE * (torch.cuda.mem_get_info(device)[0] + idle))


def fit(row_bytes: float, limit: int | None, bs: int) -> int:
    """The batch size: bs, lowered to what `limit` bytes hold at row_bytes per row (at least 1)."""
    if limit is None:
        return max(1, bs)
    return max(1, min(bs, int(limit // max(row_bytes, 1.0))))


def chunks(n: int, size: Callable[[int], int], run: Callable[[int, int], None]) -> None:
    """run(start, stop) over 0..n in chunks of size(start) rows; a CUDA out-of-memory error halves the size and
    retries the same rows, and later chunks stay at most that size. One row that does not fit re-raises. run must
    leave nothing behind when it raises (write its outputs only at the end)."""
    start, cap = 0, n
    while start < n:
        m = max(1, min(size(start), cap, n - start))
        try:
            run(start, start + m)
        except torch.cuda.OutOfMemoryError:
            if m == 1:
                raise
            cap = m // 2
            torch.cuda.empty_cache()
            continue
        start += m


def patch_bytes(cfg: Any, tokens: Sequence[int], dtype_bytes: int = 2) -> dict[str, Any]:
    """Host memory of a patch arm's donor reads (pipeline.patch_arm, passes.suffix_reads), from the config alone:
    `tokens` = per view, the donors' positions from the anchor to the end summed over donors. Every view's donors stay
    in host memory in the model dtype while the confirm's steer_eval runs ("stored"); each view is read through an fp32
    copy alive until it is split per donor ("peak": stored + the largest view's fp32 copy). On the GPU a patch adds only
    one donor's fp32 copy per edited member at a time (m x hidden x 4 bytes, far below the suffix's own activations,
    ACT_PER_HIDDEN per token and hidden unit, which cache.member_bytes already counts). The pick's locality gate holds
    one view at a time."""
    hidden = int(text_config(cfg).hidden_size)
    stored = float(sum(tokens)) * hidden * dtype_bytes
    return {
        "stored": stored,
        "peak": stored + float(max(tokens, default=0)) * hidden * 4,
        "tokens_per_view": [int(t) for t in tokens],
        "hidden": hidden,
        "dtype_bytes": int(dtype_bytes),
    }
