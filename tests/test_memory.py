"""Batch sizing from the memory budget (curveline.memory, cache.member_bytes) on synthetic configs shaped like the two
lead models, and halve-on-OOM retries in the cache path, plain passes and generate (a fake that raises
torch.cuda.OutOfMemoryError once)."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import tiny
import torch

from curveline import cache, gpu, memory

# shapes from the pinned checkpoints' config.json (text configs)
QWEN36 = SimpleNamespace(
    hidden_size=5120, num_hidden_layers=64, num_attention_heads=24, num_key_value_heads=4, head_dim=256,
    layer_types=["linear_attention"] * 3 + ["full_attention"], vocab_size=248320, linear_num_value_heads=48,
    linear_num_key_heads=16, linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
)  # fmt: skip
QWEN36.layer_types = QWEN36.layer_types * 16
GEMMA4_31B = SimpleNamespace(
    hidden_size=5376, num_hidden_layers=60, num_attention_heads=32, num_key_value_heads=16, head_dim=256,
    num_global_key_value_heads=4, global_head_dim=512, sliding_window=1024, vocab_size=262144,
    layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 10,
)  # fmt: skip
T = 1200  # a budget row's prompt, tokens


def test_kv_bytes_of_the_lead_models():
    gdn = 48 * 128 * 128 * 4 + (2 * 16 * 128 + 48 * 128) * 4 * 2  # fp32 recurrent state + bf16 conv state per layer
    assert memory.kv_bytes(QWEN36, T) == 16 * 2 * 4 * 256 * 2 * T + 48 * gdn  # ~223 MiB per row
    sliding, glob = 50 * 2 * 16 * 256 * 2 * 1024, 10 * 2 * 4 * 512 * 2 * T  # sliding layers keep 1024 tokens
    assert memory.kv_bytes(GEMMA4_31B, T) == sliding + glob  # ~894 MiB per row: 4x Qwen's
    assert memory.kv_bytes(GEMMA4_31B, 4000) - memory.kv_bytes(GEMMA4_31B, 3000) == 10 * 2 * 4 * 512 * 2 * 1000


def test_attention_transients_count_gemmas_math_kernel_and_gqa_repeats():
    # Qwen: head_dim 256 stays on the fused kernels; only the GQA repeat of keys and values (24 query heads)
    assert memory.attn_bytes(QWEN36, T, T) == 2 * 24 * 256 * T * 2
    assert memory.attn_bytes(QWEN36, 1, T) == 0  # one query position: heads packed, nothing repeated
    # Gemma: the global layers' head_dim 512 may fall back to the math kernel: 32 heads x T x T scores
    math = 32 * T * T * memory.MATH_ATTN_BYTES
    assert memory.attn_bytes(GEMMA4_31B, T, T) == 2 * 32 * 512 * T * 2 + math
    assert memory.attn_bytes(GEMMA4_31B, 1, T) == 32 * T * memory.MATH_ATTN_BYTES
    # a whole-prompt forward of a long Gemma row: the scores outweigh the activations
    assert math > T * memory.ACT_PER_HIDDEN * 5376
    assert memory.forward_row_bytes(GEMMA4_31B, T) > 2 * memory.forward_row_bytes(QWEN36, T)


def test_cache_member_bytes_are_about_the_copy_not_one_and_a_half():
    row = memory.kv_bytes(QWEN36, T)
    layer = 2 * 4 * 256 * 2 * T  # the largest layer: one full-attention layer's keys and values
    one = cache.member_bytes(row, layer, memory.attn_bytes(QWEN36, 1, T + 1), 1, 16 * 2 * 4 * 256 * 2, 5120, 1,
                             248320)  # fmt: skip
    cache_terms = one - 248320 * cache.KL_LOGIT_BYTES - (16 * 2 * 4 * 256 * 2 + memory.ACT_PER_HIDDEN * 5120)
    assert 1.0 < cache_terms / row < 1.05  # a decision read: the copy plus one layer
    longer = cache.member_bytes(row, layer, memory.attn_bytes(QWEN36, 17, T + 17), 17, 0, 5120, 17, 248320)
    assert (longer - 17 * (memory.ACT_PER_HIDDEN * 5120 + 248320 * cache.KL_LOGIT_BYTES)) / row < 1.2
    assert cache.KL_LOGIT_BYTES >= 36  # measure_many's KL: fp64 log-softmax, exp, difference, product


def test_generate_rows_fit_the_budget():
    room = 40 * 2**30  # a confirm's budget: 0.85 x (gpu_gb 100-105 - 1 - weights)
    q = memory.fit(memory.generate_row_bytes(QWEN36, 300, 32), room, 128)
    g = memory.fit(memory.generate_row_bytes(GEMMA4_31B, 300, 256), room, 96)
    assert q == 128 and 1 <= g < 96  # Gemma's KV (0.8 MB per token) caps a long-reply batch below 96
    assert memory.fit(1e30, room, 32) == 1 and memory.fit(5.0, None, 32) == 32  # the floor; no cap on the CPU


def test_tiny_configs_match_their_real_caches():
    """kv_bytes against the measured cache of the tiny models (fp32 here): exact for Qwen3.5's hybrid layers and
    Llama, at or above the cache for Gemma 2's window and Gemma 4's KV-shared tail."""
    for family, exact in (("qwen3_5", True), ("llama", True), ("gemma2", False), ("gemma4", False)):
        model = tiny.model(family)
        for n in (5, 20, 60):
            ids, mask = tiny.batch(0, (n,))
            real = cache.cache_bytes(cache.prefill(model, ids, mask))
            est = memory.kv_bytes(model.config, n, 4)
            assert est == real if exact else real <= est <= 1.1 * real, (family, n, real, est)


def test_chunks_halve_on_out_of_memory_and_stay_halved():
    seen: list[tuple[int, int]] = []

    def run(a: int, b: int) -> None:
        if b - a > 3:
            raise torch.cuda.OutOfMemoryError("fake")
        seen.append((a, b))

    memory.chunks(10, lambda _: 8, run)
    assert seen == [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10)]  # 8 -> 4 -> 2, then 2 for the rest
    with pytest.raises(torch.cuda.OutOfMemoryError):
        memory.chunks(3, lambda _: 1, lambda a, b: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("fake")))


def test_alloc_env_sets_expandable_segments_and_vllm_gets_none():
    assert gpu.alloc_env({})[gpu.ALLOC_CONF] == gpu.EXPANDABLE
    assert gpu.alloc_env({gpu.ALLOC_CONF: "max_split_size_mb:512"})[gpu.ALLOC_CONF] == "max_split_size_mb:512"
    assert gpu.ALLOC_CONF not in gpu.vllm_env({gpu.ALLOC_CONF: gpu.EXPANDABLE, "PATH": os.environ.get("PATH", "")})
