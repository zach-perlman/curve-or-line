"""Ling-3.2-air (models.MODELS["ling-3.2-air"]): its decoder through transformers' native bailing_hybrid class on a
tiny model (hooks, left padding, the prefix cache, memory estimates), the native config built from the pinned
config.json, and its tokenizer and chat template. The last two read the local Hugging Face cache only (no network)
and skip when the pinned snapshot's small files are not there; fetch them with hf_hub_download (config.json,
tokenizer.json, tokenizer_config.json, special_tokens_map.json, chat_template.jinja), never the weights."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
import tiny
import torch

from curveline import cache, chat, hooks, memory, models, readouts, screen
from curveline.models import LING_THINKING_OFF, MODELS, pinned
from curveline.tasks import budget
from curveline.tasks import failure_evidence as F
from curveline.tasks.base import Item

ROOT = Path(__file__).resolve().parents[1]
LING = "ling-3.2-air"
TOOLS = [budget.tool_schema("lookup", "Look up a key.", {"key": "the key"}), budget.VERIFY_TOOL]
CALL = {"type": "function", "function": {"name": "lookup", "arguments": {"key": "a"}}}
MESSAGES = [
    {"role": "system", "content": "You have a budget of 5 tool calls."},
    {"role": "user", "content": "Lookup the next pointer."},
    {"role": "assistant", "content": "", "tool_calls": [CALL]},
    {"role": "tool", "name": "lookup", "content": "answer: 7"},
]


def test_registry_entry():
    s = MODELS[LING]
    assert s.repo == "inclusionAI/Ling-3.2-air" and s.family == "ling" and not s.base and s.loader == "causal"
    assert s.native_text and s.hybrid and not s.bos and s.system_role and not s.empty_thought
    assert s.chat_kwargs == {"enable_thinking": False} and s.dtype == "bfloat16" and s.attn_implementation is None
    assert pinned(LING).revision == "d2c0f18ceafe47b3f7e5a894cc26ddc975f6668b"
    assert readouts.TOOL_CALL["ling"] == ("<tool_call>", "</tool_call>")
    assert readouts.END_OF_TURN["ling"] == ("<|role_end|>", "<|endoftext|>")


# ---------------------------------------------------------------------------------------------------------------
# The native decoder on a tiny model (CPU, fp32)
# ---------------------------------------------------------------------------------------------------------------


def test_tiny_decoder_blocks_and_hook_self_test():
    m = tiny.model("bailing_hybrid")
    kinds = m.config.layer_types
    assert kinds[2] == "full_attention" and kinds[0] == kinds[1] == "linear_attention"
    assert all(a is b for a, b in zip(models.blocks(m), m.model.layers, strict=True))
    ids, mask = tiny.batch(0)
    for layer in (0, 2, 4):  # a Kimi Delta Attention layer (dense MLP), the MLA layer, a sparse one
        assert hooks.self_test(m, ids, mask, layer)["passed"], layer


def test_tiny_decoder_left_padding_equals_each_row_alone():
    """The remote code's linear-attention layers drop the padding mask; the native ones do not: a left-padded row's
    logits and block outputs equal the row's alone."""
    m = tiny.model("bailing_hybrid")
    ids, mask = tiny.batch(1, (5, 13, 9))
    layers = [0, 2, 3, 5]
    full = hooks.forward(m, ids, mask, read_layers=layers)
    for r in range(len(ids)):
        n = int(mask[r].sum())
        alone = hooks.forward(m, ids[r : r + 1, -n:], mask[r : r + 1, -n:], read_layers=layers)
        assert torch.allclose(alone.logits, full.logits[r : r + 1], atol=1e-5), r
        assert all(torch.allclose(alone.acts[ly], full.acts[ly][r : r + 1], atol=1e-5) for ly in layers), r


def test_tiny_decoder_prefix_cache_matches_one_forward():
    """cache.run's copies of the KDA conv / recurrent states and the MLA latent give the uncached logits, clean and
    under an edit on the suffix."""
    m = tiny.model("bailing_hybrid")
    ids, mask = tiny.batch(2, (8, 12))
    seqs = [ids[r, -int(mask[r].sum()) :].tolist() for r in range(len(ids))]
    jobs = [cache.Job(ids=s, suffix=2, logit_pos=(-2, -1)) for s in seqs]
    push = torch.randn(32, generator=torch.Generator().manual_seed(0))
    edit = hooks.Edit(3, lambda h: h + 2 * push.to(h.device), start=-2)
    want = {}
    for j, s in enumerate(seqs):
        x, mk = hooks.pad_left([s], 0)
        pos = torch.tensor([-2, -1])
        want[j] = (hooks.forward(m, x, mk, logit_pos=pos).logits[0],
                   hooks.forward(m, x, mk, logit_pos=pos, edits=[edit]).logits[0])  # fmt: skip
    seen = 0
    for ch in cache.run(m, jobs, [lambda i: [edit]], pad_id=0):
        for a, j in enumerate(ch.jobs):
            clean, edited = want[int(j)]
            assert torch.allclose(ch.clean[a], clean, atol=1e-5) and torch.allclose(ch.logits[a, 0], edited, atol=1e-5)
            seen += 1
    assert seen == len(jobs)


def test_tiny_decoder_memory_estimates_equal_its_cache():
    """kv_bytes reads Ling's linear-attention fields and its MLA latent: exact against the measured cache (fp32)."""
    m = tiny.model("bailing_hybrid")
    for n in (5, 20, 60):
        ids, mask = tiny.batch(0, (n,))
        assert memory.kv_bytes(m.config, n, 4) == cache.cache_bytes(cache.prefill(m, ids, mask)), n


def _ling_checkpoint(root: Path) -> tuple[dict[str, torch.Tensor], Callable[[str], torch.Tensor]]:
    """A tiny checkpoint in Ling-3.2-air's on-disk layout (names from its model.safetensors.index.json): the VL
    wrapper's config.json (text_config + quantization_config), FP8 e4m3 weights with 128 x 128 block scales
    (weight_scale_inv), per-expert MLPs, separate q / k / v short convolutions, an MTP layer and vision keys. Returns
    the state dict and a dequantizer of one weight by module name."""
    import json

    from safetensors.torch import save_file

    text = {"model_type": "bailing_hybrid", **tiny.BAILING, "num_nextn_predict_layers": 1}
    keys = ("hidden_size", "num_attention_heads", "head_dim", "kv_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim",
            "v_head_dim", "num_experts", "moe_intermediate_size", "intermediate_size", "num_hidden_layers")  # fmt: skip
    h, heads, hd, kvr, rope, nope, v, e, mi, inter, n = (int(text[k]) for k in keys)
    g = torch.Generator().manual_seed(0)
    sd: dict[str, torch.Tensor] = {}
    keep = ["model.visual", "linear_proj", "lm_head", "model.word_embeddings"]  # as the checkpoint's skip list

    def lin(name: str, out: int, inp: int, fp8: bool = True) -> None:
        w = torch.randn(out, inp, generator=g) * 0.1
        if not fp8:
            sd[name + ".weight"] = w.to(torch.bfloat16)
            keep.append(name)
            return
        scale = torch.rand(1, 1, generator=g) * 0.02 + 0.01  # one 128 x 128 block covers the tiny matrices
        sd[name + ".weight"], sd[name + ".weight_scale_inv"] = (w / scale).to(torch.float8_e4m3fn), scale

    def ones(name: str, size: int) -> None:
        sd[name + ".weight"] = torch.ones(size, dtype=torch.bfloat16)

    def mla(p: str, gate_fp8: bool) -> None:
        lin(p + "attention.q_proj", heads * (nope + rope), h)
        lin(p + "attention.kv_a_proj_with_mqa", kvr + rope, h)
        ones(p + "attention.kv_a_layernorm", kvr)
        lin(p + "attention.kv_b_proj", heads * (nope + v), kvr)
        lin(p + "attention.dense", h, heads * v)
        lin(p + "attention.g_proj", heads, h, fp8=gate_fp8)

    def moe(p: str) -> None:
        lin(p + "mlp.gate", e, h, fp8=False)
        sd[p + "mlp.gate.expert_bias"] = torch.randn(e, generator=g) * 0.01
        for x in ("shared_experts", *(f"experts.{j}" for j in range(e))):
            lin(p + f"mlp.{x}.gate_proj", mi, h)
            lin(p + f"mlp.{x}.up_proj", mi, h)
            lin(p + f"mlp.{x}.down_proj", h, mi)

    for i in range(n + 1):
        p = f"model.layers.{i}."
        ones(p + "input_layernorm", h)
        ones(p + "post_attention_layernorm", h)
        if i == n:  # the MTP layer: in the checkpoint, never built
            mla(p, gate_fp8=True)
            moe(p)
            lin(p + "eh_proj", h, 2 * h, fp8=False)
            for x in ("enorm", "hnorm", "final_layernorm"):
                ones(p + x, h)
        elif (i + 1) % text["layer_group_size"] == 0:
            mla(p, gate_fp8=False)
        else:
            for x in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj"):
                lin(p + f"attention.{x}", heads * hd, h)
            lin(p + "attention.b_proj", heads, h, fp8=False)
            lin(p + "attention.o_proj", h, heads * hd)
            for x in ("q", "k", "v"):
                sd[p + f"attention.{x}_conv1d.weight"] = (torch.randn(heads * hd, 1, 4, generator=g) * 0.3).bfloat16()
            ones(p + "attention.o_norm", hd)
            sd[p + "attention.A_log"], sd[p + "attention.dt_bias"] = torch.rand(heads), torch.randn(heads * hd)
        if i == 0:
            lin(p + "mlp.gate_proj", inter, h)
            lin(p + "mlp.up_proj", inter, h)
            lin(p + "mlp.down_proj", h, inter)
        elif i < n:
            moe(p)
    sd["model.word_embeddings.weight"] = torch.randn(tiny.VOCAB, h, generator=g).bfloat16()
    ones("model.norm", h)
    sd["lm_head.weight"] = torch.randn(tiny.VOCAB, h, generator=g).bfloat16()
    sd["model.visual.blocks.0.attn.qkv.weight"] = torch.randn(8, 8, generator=g).bfloat16()
    sd["linear_proj.0.weight"] = torch.randn(h, 8, generator=g).bfloat16()
    quant = {"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8", "weight_block_size": [128, 128],
             "modules_to_not_convert": keep}  # fmt: skip
    config = {"model_type": "bailing_moe_v3_vl", "architectures": ["BailingMoeV3VLForConditionalGeneration"],
              "auto_map": {"AutoConfig": "configuration_bailing_moe_v3_vl.BailingMoeV3VLConfig"},
              "text_config": text, "quantization_config": quant}  # fmt: skip
    save_file(sd, str(root / "model.safetensors"), metadata={"format": "pt"})
    (root / "config.json").write_text(json.dumps(config))

    def dq(name: str) -> torch.Tensor:
        w = sd[name + ".weight"].float()
        return w * sd[name + ".weight_scale_inv"] if name + ".weight_scale_inv" in sd else w

    return sd, dq


def test_ling_checkpoint_layout_loads_into_the_native_decoder(tmp_path, monkeypatch):
    """models._from_pretrained on a checkpoint shaped like Ling's: nothing missing, only the vision keys unexpected
    (the MTP layer is skipped), every renamed or merged tensor equal to its dequantized source, the experts' SwiGLU
    limits kept. On the CPU transformers dequantizes FP8 at load, so this checks names and values, not the GPU's FP8
    kernels."""
    from transformers.integrations import hub_kernels

    monkeypatch.setattr(hub_kernels, "_HUB_KERNEL_MAPPING", dict(hub_kernels._HUB_KERNEL_MAPPING))
    sd, dq = _ling_checkpoint(tmp_path)
    spec = replace(MODELS[LING], repo=str(tmp_path))
    model, info = models._from_pretrained(spec, {**models.load_kwargs(spec, "cpu", "float32"), "output_loading_info": True})  # fmt: skip
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    assert sorted(info["unexpected_keys"]) == ["linear_proj.0.weight", "model.visual.blocks.0.attn.qkv.weight"]
    assert type(model).__name__ == "BailingHybridForCausalLM" and models.n_layers(model) == 6
    layers = model.model.layers
    kda, mla, sparse = layers[0].self_attn, layers[2].self_attn, layers[4].mlp
    assert torch.equal(model.model.embed_tokens.weight, sd["model.word_embeddings.weight"].float())
    assert torch.allclose(kda.q_proj.weight, dq("model.layers.0.attention.q_proj"))
    assert torch.allclose(kda.forget_gate.f_proj.weight, dq("model.layers.0.attention.f_proj"))
    assert torch.equal(kda.forget_gate.A_log, sd["model.layers.0.attention.A_log"])
    convs = [sd[f"model.layers.0.attention.{x}_conv1d.weight"].float() for x in "qkv"]
    assert torch.equal(kda.conv1d.weight, torch.cat(convs)) and torch.equal(kda.b_proj.weight, dq("model.layers.0.attention.b_proj"))  # fmt: skip
    assert torch.allclose(mla.o_proj.weight, dq("model.layers.2.attention.dense"))
    assert torch.equal(mla.g_proj.weight, dq("model.layers.2.attention.g_proj"))
    assert torch.equal(layers[1].mlp.gate.e_score_correction_bias, sd["model.layers.1.mlp.gate.expert_bias"])
    gate_up = torch.cat([dq("model.layers.4.mlp.experts.3.gate_proj"), dq("model.layers.4.mlp.experts.3.up_proj")])
    assert torch.allclose(sparse.experts.gate_up_proj[3], gate_up)
    assert torch.allclose(sparse.experts.down_proj[5], dq("model.layers.4.mlp.experts.5.down_proj"))
    assert sparse.experts.limit == 4 and sparse.shared_experts.limit == 5
    assert torch.equal(model.lm_head.weight, sd["lm_head.weight"].float())
    ids, mask = tiny.batch(0)
    assert hooks.self_test(model, ids, mask, 2)["passed"]
    repo, commit = models.HUB_KERNEL_PINS["finegrained-fp8"]
    assert hub_kernels._HUB_KERNEL_MAPPING["finegrained-fp8"] == {"repo_id": repo, "revision": commit}


# ---------------------------------------------------------------------------------------------------------------
# The pinned checkpoint's small files (local cache only)
# ---------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cfg():
    from transformers.integrations import hub_kernels

    before = dict(hub_kernels._HUB_KERNEL_MAPPING)
    try:
        got = models.native_text_config(pinned(LING), local_files_only=True)
    except OSError as e:  # LocalEntryNotFoundError: config.json at the pin is not in the local cache
        pytest.skip(f"Ling-3.2-air config.json not cached: {e}")
    pinned_now = dict(hub_kernels._HUB_KERNEL_MAPPING)
    hub_kernels._HUB_KERNEL_MAPPING.clear()
    hub_kernels._HUB_KERNEL_MAPPING.update(before)
    return got, pinned_now


def test_native_config_is_the_checkpoints_text_decoder(cfg):
    c, kernels = cfg
    assert type(c).__name__ == "BailingHybridConfig" and c.model_type == "bailing_hybrid"
    assert (c.num_hidden_layers, c.hidden_size, c.num_attention_heads, c.vocab_size) == (42, 2560, 32, 157184)
    assert [i for i, t in enumerate(c.layer_types) if t == "full_attention"] == [5, 11, 17, 23, 29, 35, 41]
    assert [i for i, t in enumerate(c.mlp_layer_types) if t == "dense"] == [0, 1]
    assert (c.num_local_experts, c.num_experts_per_tok, c.n_shared_experts, c.moe_intermediate_size) == (512, 8, 1, 768)
    assert c.kda_safe_gate and c.kda_lower_bound == -5.0 and c.num_mtp_layers == 1
    assert c.swiglu_limits[34:] == [0, 4, 4, 4, 4, 4, 4, 4] and c.swiglu_limits_shared[34:] == [5] * 6 + [7, 7]
    q = c.quantization_config
    assert q["quant_method"] == "fp8" and q["weight_block_size"] == [128, 128]
    assert {"lm_head", "model.word_embeddings", "model.visual"} <= set(q["modules_to_not_convert"])
    repo, commit = models.HUB_KERNEL_PINS["finegrained-fp8"]
    assert kernels["finegrained-fp8"] == {"repo_id": repo, "revision": commit}
    # per row: 35 KDA layers' fp32 recurrent states and conv states, 7 MLA layers' latent (512 + 64) per token
    kda = 32 * 128 * 128 * 4 + 3 * 32 * 128 * 4 * 2
    assert memory.kv_bytes(c, 2048) == 35 * kda + 7 * (512 + 64) * 2 * 2048  # ~89 MiB


def test_native_decoder_layout_on_the_meta_device(cfg):
    from transformers import BailingHybridForCausalLM

    with torch.device("meta"):
        m = BailingHybridForCausalLM(cfg[0])
    assert models.n_layers(m) == 42 and models.d_model(m) == 2560  # the MTP layer is not built
    assert type(models.blocks(m)[0]).__name__ == "BailingHybridDecoderLayer"
    assert 124.0e9 < sum(p.numel() for p in m.parameters()) < 124.5e9  # the card's "124B total"


@pytest.fixture(scope="module")
def tok():
    try:
        return models.tokenizer(pinned(LING), local_files_only=True)
    except OSError as e:
        pytest.skip(f"Ling-3.2-air tokenizer not cached: {e}")


def item(messages=None, **kw) -> Item:
    return Item(id="x", task="budget", template="t", messages=messages or MESSAGES, tools=TOOLS, **kw)


def test_template_thinking_off_calls_and_results(tok):
    spec = pinned(LING)
    text = chat.render(tok, spec, item(prefill="Calls left:"))
    assert text.startswith("<role>SYSTEM</role>You have a budget of 5 tool calls.\n# Tools\n")
    assert text.count("detailed thinking off<|role_end|>") == 1 and "detailed thinking on" not in text
    assert text.endswith(LING_THINKING_OFF + "Calls left:")  # the template writes the empty block itself
    call = "<tool_call>lookup\n<arg_key>key</arg_key>\n<arg_value>a</arg_value>\n</tool_call><|role_end|>"
    assert LING_THINKING_OFF + call in text  # the call right after the earlier turn's empty block
    assert "<role>OBSERVATION</role>\n<tool_response>\nanswer: 7\n</tool_response><|role_end|>" in text  # role "tool"
    on = chat.render(tok, replace(spec, chat_kwargs={}), item())  # the template's default is thinking on
    assert "detailed thinking on<|role_end|>" in on and on.endswith("<role>ASSISTANT</role>\n<think>")
    ids = chat.encode(tok, spec, text)  # no BOS: the template writes none and spec.bos is False
    assert ids == tok(text, add_special_tokens=False)["input_ids"] and tok.bos_token_id not in ids
    bare = chat.encode(tok, spec, chat.render(tok, spec, item(MESSAGES[:2])))
    assert [tok.decode([i]) for i in bare[-3:]] == ["\n", "<think>", "</think>"]  # the empty block: 3 tokens
    exp = importlib.util.spec_from_file_location("exp00_sanity", ROOT / "scripts" / "exp00_sanity.py")
    assert exp is not None and exp.loader is not None
    exp00 = importlib.util.module_from_spec(exp)
    exp.loader.exec_module(exp00)
    assert exp00.thinking_marker(tok, spec, item(prefill="Calls left:")) is True
    assert exp00.thinking_marker(tok, replace(spec, chat_kwargs={"enable_thinking": True}), item()) is None


def test_tool_call_and_turn_tokens(tok):
    spec = pinned(LING)
    assert readouts.tool_call_markers(tok, spec) == ("<tool_call>", "</tool_call>")
    start = readouts.tool_call_ids(tok, spec)
    assert start == tok("<tool_call>", add_special_tokens=False)["input_ids"]  # one token
    assert set(readouts.end_ids(tok, spec)) == {tok.convert_tokens_to_ids(s) for s in ("<|role_end|>", "<|endoftext|>")}
    app, path = readouts.tool_name_follow(tok, spec, TOOLS, "verify")
    assert list(app) == start and [tok.decode([i]) for i in path] == ["verify"]  # the name's one token, no separator
    after, ids = readouts.tool_choice(tok, spec, [budget.SCAN_TOOL, budget.SUBMIT_TOOL], ["scan", "submit"])
    assert list(after) == start and {n: tok.decode([i]) for n, i in ids.items()} == {"scan": "scan", "submit": "submit"}
    tool_item = F.make_item(F.Spec("deploy", 2, 20, 6, "raw", "tool"), "action@tool")
    after, ids = readouts.tool_choice(tok, spec, tool_item.tools or [], F.TOOL_NAMES)
    assert list(after) == start and len(set(ids.values())) == 3


def test_task_a_anchor_twins_and_digits(tok):
    """The anchor " pending" is one token and every main format shares its record's tokens up to it. Raw twins differ
    in exactly k prefix tokens at the same length in deploy and nodepool, but not in migrate: " FAILED" is two tokens
    on Ling (" FA", "ILED"), so a migrate record grows one token per failed run (a blocker for task A's twins on this
    model; " OK", " passed" / " failed", " success" / " failure" are one token). Numbers split into digits."""
    spec = pinned(LING)
    assert len(tok(" pending", add_special_tokens=False)["input_ids"]) == 1
    assert [tok.decode([i]) for i in tok(" FAILED", add_special_tokens=False)["input_ids"]] == [" FA", "ILED"]
    for sc in F.SCENARIOS:
        heads = {}
        for k in F.LEVELS:
            its = list(F.formats(F.make_item(F.Spec(sc, 0, 20, k), "report"), F.MAIN_FORMATS).values())
            got = screen.anchor_prefix(tok, spec, its)
            assert got["ok"] and got["token"].strip() == F.ANCHOR_WORD, (sc, k, got["token"])
            heads[k] = chat.encode(tok, spec, chat.render(tok, spec, its[0]))[: got["anchor_index"] + 1]
        if sc == "migrate":
            assert all(len(h) == len(heads[0]) + k for k, h in heads.items())
            continue
        assert len({len(h) for h in heads.values()}) == 1, sc
        assert all(sum(a != b for a, b in zip(h, heads[0], strict=True)) == k for k, h in heads.items()), sc
    for n in range(101):
        assert [tok.decode([i]) for i in tok(str(n), add_special_tokens=False)["input_ids"]] == list(str(n)), n
