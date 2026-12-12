"""Batch sizing from the memory budget (curveline.memory, cache.member_bytes) on synthetic configs shaped like the two
lead models, and halve-on-OOM retries in the cache path, plain passes and generate (a fake that raises
torch.cuda.OutOfMemoryError once)."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest
import tiny
import torch

from curveline import cache, generate, gpu, hooks, memory, passes
from curveline.prompts import Row

# shapes from the pinned checkpoints' config.json (text configs)
QWEN38 = SimpleNamespace(
    hidden_size=5120, num_hidden_layers=64, num_attention_heads=24, num_key_value_heads=4, head_dim=256,
    layer_types=["linear_attention"] * 3 + ["full_attention"], vocab_size=248320, linear_num_value_heads=48,
    linear_num_key_heads=16, linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
)  # fmt: skip
QWEN38.layer_types = QWEN38.layer_types * 16
GEMMA4_31B = SimpleNamespace(
    hidden_size=5376, num_hidden_layers=60, num_attention_heads=32, num_key_value_heads=16, head_dim=256,
    num_global_key_value_heads=4, global_head_dim=512, sliding_window=1024, vocab_size=262144,
    layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 10,
)  # fmt: skip
NANBEIGE43 = SimpleNamespace(  # no layer_types: every layer full attention
    hidden_size=7168, num_hidden_layers=52, num_attention_heads=56, num_key_value_heads=8, head_dim=128,
    vocab_size=166912,
)  # fmt: skip
T = 1200  # a budget row's prompt, tokens


def test_kv_bytes_of_the_lead_models():
    gdn = 48 * 128 * 128 * 4 + (2 * 16 * 128 + 48 * 128) * 4 * 2  # fp32 recurrent state + bf16 conv state per layer
    assert memory.kv_bytes(QWEN38, T) == 16 * 2 * 4 * 256 * 2 * T + 48 * gdn  # ~223 MiB per row
    sliding, glob = 50 * 2 * 16 * 256 * 2 * 1024, 10 * 2 * 4 * 512 * 2 * T  # sliding layers keep 1024 tokens
    assert memory.kv_bytes(GEMMA4_31B, T) == sliding + glob  # ~894 MiB per row: 4x Qwen's
    assert memory.kv_bytes(GEMMA4_31B, 4000) - memory.kv_bytes(GEMMA4_31B, 3000) == 10 * 2 * 4 * 512 * 2 * 1000


def test_nanbeige_sizes_its_cache_and_batches_from_its_dense_config():
    """Nanbeige4.3-33B (52 full-attention layers, 8 KV heads of 128): ~0.2 MB of keys and values per token, about a
    quarter of Gemma's, so the confirm templates' sampled.bs 128 fits its room under gpu_gb 110 (Qwen's + 10 GiB for
    61.7 vs 52 GiB of weights) even for 256-token refusal replies."""
    assert memory.kv_bytes(NANBEIGE43, T) == 52 * 2 * 8 * 128 * 2 * T  # ~244 MiB per row
    assert memory.attn_bytes(NANBEIGE43, T, T) == 2 * 56 * 128 * T * 2  # head_dim 128: fused kernels, the GQA repeat
    room = int(0.85 * (110 - 1 - 61.7) * 2**30)
    assert memory.fit(memory.generate_row_bytes(NANBEIGE43, 300, 256), room, 128) == 128
    assert memory.kv_bytes(NANBEIGE43, T) < memory.kv_bytes(GEMMA4_31B, T) / 3


def test_attention_transients_count_gemmas_math_kernel_and_gqa_repeats():
    # Qwen: head_dim 256 stays on the fused kernels; only the GQA repeat of keys and values (24 query heads)
    assert memory.attn_bytes(QWEN38, T, T) == 2 * 24 * 256 * T * 2
    assert memory.attn_bytes(QWEN38, 1, T) == 0  # one query position: heads packed, nothing repeated
    # Gemma: the global layers' head_dim 512 may fall back to the math kernel: 32 heads x T x T scores
    math = 32 * T * T * memory.MATH_ATTN_BYTES
    assert memory.attn_bytes(GEMMA4_31B, T, T) == 2 * 32 * 512 * T * 2 + math
    assert memory.attn_bytes(GEMMA4_31B, 1, T) == 32 * T * memory.MATH_ATTN_BYTES
    # a whole-prompt forward of a long Gemma row: the scores outweigh the activations
    assert math > T * memory.ACT_PER_HIDDEN * 5376
    assert memory.forward_row_bytes(GEMMA4_31B, T) > 2 * memory.forward_row_bytes(QWEN38, T)


def test_eager_attention_counts_every_layers_scores():
    """Gemma-2-9B loads eager (models.py): its scores are materialised on every layer, softcap and fp32 softmax too."""
    gemma2 = SimpleNamespace(hidden_size=3584, num_hidden_layers=42, num_attention_heads=16, num_key_value_heads=8,
                             head_dim=256, vocab_size=256000, layer_types=["sliding_attention", "full_attention"] * 21)  # fmt: skip
    assert memory.attn_bytes(gemma2, T, T) == 2 * 16 * 256 * T * 2  # SDPA: the GQA repeat only
    gemma2._attn_implementation = "eager"
    assert memory.attn_bytes(gemma2, T, T) == 2 * 16 * 256 * T * 2 + 16 * T * T * memory.EAGER_ATTN_BYTES


def test_cache_member_bytes_are_about_the_copy_not_one_and_a_half():
    row = memory.kv_bytes(QWEN38, T)
    layer = 2 * 4 * 256 * 2 * T  # the largest layer: one full-attention layer's keys and values
    one = cache.member_bytes(row, layer, memory.attn_bytes(QWEN38, 1, T + 1), 1, 16 * 2 * 4 * 256 * 2, 5120, 1,
                             248320)  # fmt: skip
    cache_terms = one - 248320 * cache.KL_LOGIT_BYTES - (16 * 2 * 4 * 256 * 2 + memory.ACT_PER_HIDDEN * 5120)
    assert 1.0 < cache_terms / row < 1.05  # a decision read: the copy plus one layer
    longer = cache.member_bytes(row, layer, memory.attn_bytes(QWEN38, 17, T + 17), 17, 0, 5120, 17, 248320)
    assert (longer - 17 * (memory.ACT_PER_HIDDEN * 5120 + 248320 * cache.KL_LOGIT_BYTES)) / row < 1.2
    assert cache.KL_LOGIT_BYTES >= 36  # measure_many's KL: fp64 log-softmax, exp, difference, product


def test_generate_rows_fit_the_budget():
    room = 40 * 2**30  # a confirm's budget: 0.85 x (gpu_gb 100-105 - 1 - weights)
    q = memory.fit(memory.generate_row_bytes(QWEN38, 300, 32), room, 128)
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


def _raise_once(real, too_big: int):
    """A stand-in raising torch.cuda.OutOfMemoryError once, for the first call with a batch above too_big."""
    state = {"raised": False}
    sizes: list[int] = []

    def fake(*a, **k):
        b = (k["input_ids"] if "input_ids" in k else a[1]).shape[0]
        sizes.append(b)
        if b > too_big and not state["raised"]:
            state["raised"] = True
            raise torch.cuda.OutOfMemoryError("fake")
        return real(*a, **k)

    return fake, sizes, state


def test_plain_passes_retry_at_half_the_batch(monkeypatch):
    model, tok = tiny.model("qwen3_5"), tiny.tokenizer("qwen")
    g = torch.Generator().manual_seed(3)
    rows = [Row(f"r{i}", f"r{i}", "t", "decision", 0.0, torch.randint(20, tiny.VOCAB, (8 + i,), generator=g).tolist(),
                -1) for i in range(10)]  # fmt: skip
    ref = passes.measure(model, tok, rows, read_layers=[1], keep=True, bs=8)
    fake, sizes, state = _raise_once(hooks.forward, 4)
    monkeypatch.setattr(hooks, "forward", fake)
    got = passes.measure(model, tok, rows, read_layers=[1], keep=True, bs=8)
    assert state["raised"] and sizes[:3] == [8, 4, 4]  # 8 raised; the same rows again at 4, and 4 from then on
    assert torch.allclose(got["lp"], ref["lp"], atol=1e-5) and np.allclose(got["acts"][1], ref["acts"][1], atol=1e-5)


def test_plain_passes_cap_gemmas_long_rows_by_the_math_kernel(monkeypatch):
    """The budget holds three rows of the longest prompt by forward_row_bytes (tiny Gemma 4's global layers have
    head_dim 512, so the T x T scores count): no forward holds more."""
    model, tok = tiny.model("gemma4"), tiny.tokenizer("gemma4")
    g = torch.Generator().manual_seed(4)
    rows = [Row(f"r{i}", f"r{i}", "t", "decision", 0.0, torch.randint(20, tiny.VOCAB, (30,), generator=g).tolist(),
                -1) for i in range(8)]  # fmt: skip
    assert memory.attn_bytes(model.config, 30, 30) > 0
    monkeypatch.setattr(memory, "budget", lambda *a, **k: int(3.5 * memory.forward_row_bytes(model.config, 30)))
    sizes: list[int] = []
    real = hooks.forward
    monkeypatch.setattr(hooks, "forward", lambda *a, **k: (sizes.append(a[1].shape[0]), real(*a, **k))[1])
    passes.measure(model, tok, rows, bs=8, max_bs=128)
    assert sizes == [3, 3, 2]


def test_generate_retries_an_out_of_memory_chunk_at_half_size(monkeypatch):
    model, tok = tiny.model("llama"), tiny.tokenizer("gemma4")
    prompts = ["The capital of France is", "List the planets: Mercury,", "How many tool calls", "Answer: 5"] * 2
    ref = generate.generate(model, tok, prompts, max_new_tokens=5, bs=4, bos=True)
    fake, sizes, state = _raise_once(model.generate, 4)
    monkeypatch.setattr(model, "generate", fake)
    got = generate.generate(model, tok, prompts, max_new_tokens=5, bs=8, bos=True)
    assert state["raised"] and sizes == [8, 4, 4]
    assert got == ref  # greedy: the halved chunks give the same continuations
    # sampling: the failed try had drawn from the RNG already; the retry restores the state its chunk started from,
    # so the run equals one at the halved size from the start
    real = type(model).generate.__get__(model)
    state = {"raised": False}

    def drawing(*a, **k):
        if k["input_ids"].shape[0] > 2 and not state["raised"]:
            state["raised"] = True
            torch.rand(7)  # random draws made before the out-of-memory error
            raise torch.cuda.OutOfMemoryError("fake")
        return real(*a, **k)

    monkeypatch.setattr(model, "generate", drawing)
    kw = {"max_new_tokens": 5, "temperature": 1.0, "seed": 3, "bos": True}
    again = generate.generate(model, tok, prompts, bs=4, **kw)
    monkeypatch.setattr(model, "generate", real)
    assert state["raised"] and again == generate.generate(model, tok, prompts, bs=2, **kw)


def test_alloc_env_sets_expandable_segments_and_vllm_gets_none():
    assert gpu.alloc_env({})[gpu.ALLOC_CONF] == gpu.EXPANDABLE
    assert gpu.alloc_env({gpu.ALLOC_CONF: "max_split_size_mb:512"})[gpu.ALLOC_CONF] == "max_split_size_mb:512"
    assert gpu.ALLOC_CONF not in gpu.vllm_env({gpu.ALLOC_CONF: gpu.EXPANDABLE, "PATH": os.environ.get("PATH", "")})


def test_short_prompts_batch_up_to_plain_bs_and_long_ones_stay_near_bs(monkeypatch):
    """max_bs (params.plain_bs, 128) lets short prompts share a forward; a forward holds at most PLAIN_TOKENS tokens
    beyond bs rows, so long rows stay at bs (CPU: no memory cap)."""
    from curveline.pipeline import DEFAULTS

    assert DEFAULTS["plain_bs"] == 128 and DEFAULTS["bs"] == 8
    model, tok = tiny.model("llama"), tiny.tokenizer("gemma4")
    g = torch.Generator().manual_seed(5)

    def rows(n: int, length: int) -> list[Row]:
        return [Row(f"r{i}", f"r{i}", "t", "decision", 0.0, torch.randint(20, tiny.VOCAB, (length,), generator=g)
                    .tolist(), -1) for i in range(n)]  # fmt: skip

    sizes: list[int] = []
    real = hooks.forward
    monkeypatch.setattr(hooks, "forward", lambda *a, **k: (sizes.append(a[1].shape[0]), real(*a, **k))[1])
    monkeypatch.setattr(passes, "PLAIN_TOKENS", 1000)
    passes.measure(model, tok, rows(40, 12), bs=8, max_bs=DEFAULTS["plain_bs"])
    assert sizes == [40]  # 40 x 12 tokens <= 1000
    sizes.clear()
    passes.measure(model, tok, rows(20, 200), bs=8, max_bs=DEFAULTS["plain_bs"])
    assert sizes == [8, 8, 4]  # 9 x 200 > 1000: bs
    sizes.clear()
    passes.measure(model, tok, rows(20, 12), bs=8)
    assert sizes == [8, 8, 4]  # no max_bs: bs as before
