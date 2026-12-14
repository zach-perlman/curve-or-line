import json

import pytest
import tiny
import torch
from torch import nn

from curveline import models
from curveline.models import MODELS, blocks, d_model, describe, n_layers, pinned

REPOS = {
    "qwen3.8-27b": "Qwen/Qwen3.8-27B",
    "qwen3.6-27b": "Qwen/Qwen3.6-27B",  # the earlier primary: day-1 comparison only
    "qwen4-35b-a3b": "Qwen/Qwen4-35B-A3B",  # the next model if Qwen3.8-27B fails Gate B: registered, never run
    "nanbeige4.3-33b": "Nanbeige/Nanbeige4.3-33B",  # the replication model (Gate D)
    "gemma-4-31b-it": "google/gemma-4-31B-it",
    "gemma-4-31b": "google/gemma-4-31B",
    "ling-3.2-air": "inclusionAI/Ling-3.2-air",  # a candidate third model: registered and pinned, in no plan
    "qwen3.5-9b": "Qwen/Qwen3.5-9B",
    "qwen3.5-9b-base": "Qwen/Qwen3.5-9B-Base",
    "qwen3.5-0.8b": "Qwen/Qwen3.5-0.8B",
    "gemma-2-9b": "google/gemma-2-9b",
    "qwen3-8b-base": "Qwen/Qwen3-8B-Base",
    "qwen3guard-gen-0.6b": "Qwen/Qwen3Guard-Gen-0.6B",
    "qwen3guard-gen-4b": "Qwen/Qwen3Guard-Gen-4B",  # the second harm rating (refusal levels)
}


def test_registry_is_exactly_the_spec():
    assert {k: s.repo for k, s in MODELS.items()} == REPOS
    assert all(s.key == k and s.revision is None for k, s in MODELS.items())


def test_registry_prompting_facts():
    for s in MODELS.values():
        chat_model = not s.base and s.key not in (models.GUARD, models.GUARD_4B)  # the guards: no thinking switch
        if s.family in ("qwen3_5", "qwen3"):
            assert not s.bos and s.loader == "causal"
            assert s.chat_kwargs.get("enable_thinking") is (False if chat_model else None)
        assert s.hybrid == (s.family in ("qwen3_5", "ling"))  # gated DeltaNet / Kimi Delta Attention layers
        assert s.native_text == (s.family == "ling")
    guard = MODELS[models.GUARD]
    assert guard.family == "qwen3" and not guard.base and guard.chat_kwargs == {} and not guard.empty_thought
    q8 = MODELS["qwen3-8b-base"]  # Simplex's "Qwen3-8B" control: the base checkpoint, raw text, no BOS
    assert q8.base and not q8.bos and q8.chat_kwargs == {} and q8.family == "qwen3"
    g4, g4b = MODELS["gemma-4-31b-it"], MODELS["gemma-4-31b"]
    assert g4.loader == g4b.loader == "multimodal" and g4.bos and g4b.bos and g4b.base and not g4.base
    assert g4.empty_thought and not g4b.empty_thought and g4.chat_kwargs == {"enable_thinking": False}
    nb = MODELS["nanbeige4.3-33b"]  # dense Llama with a Qwen-style template; its BOS <|im_start|> opens every turn
    assert nb.family == "nanbeige" and not nb.bos and not nb.base and nb.loader == "causal" and not nb.hybrid
    assert nb.chat_kwargs == {"enable_thinking": False} and not nb.empty_thought and nb.system_role
    g2 = MODELS["gemma-2-9b"]
    assert g2.base and g2.bos and not g2.system_role
    assert [k for k, s in MODELS.items() if s.base] == ["gemma-4-31b", "qwen3.5-9b-base", "gemma-2-9b", "qwen3-8b-base"]


def test_gemma2_loads_with_eager_attention_and_the_others_unchanged():
    """Gemma-2-9B caps its attention logits, which SDPA ignores: it loads eager; no other model names a kernel."""
    for key, spec in MODELS.items():
        kw = models.load_kwargs(spec, device="cpu")
        assert kw["use_kernels"] is False and kw["dtype"] == torch.bfloat16 and kw["device_map"] == "cpu"
        if key == "gemma-2-9b":
            assert kw["attn_implementation"] == "eager"
        else:
            assert "attn_implementation" not in kw and spec.attn_implementation is None
            assert set(kw) == {"revision", "dtype", "device_map", "use_kernels"}


def test_pinned_reads_revisions(tmp_path, monkeypatch):
    path = tmp_path / "revisions.json"
    assert pinned("qwen3.8-27b", path).revision is None
    path.write_text(json.dumps({"qwen3.8-27b": "abc123"}))
    assert pinned("qwen3.8-27b", path).revision == "abc123"
    assert MODELS["qwen3.8-27b"].revision is None  # the registry itself is untouched
    with pytest.raises(ValueError, match="unknown model"):
        pinned("gpt-2")
    monkeypatch.setattr(models, "REVISIONS", tmp_path / "none.json")
    with pytest.raises(ValueError, match="not pinned"):
        models.load("qwen3.5-0.8b", device="cpu")


@pytest.mark.parametrize(
    ("family", "path"),
    [
        ("qwen3_5", "model.layers"),
        ("qwen3_5_mm", "model.language_model.layers"),
        ("gemma4", "model.layers"),
        ("gemma4_mm", "model.language_model.layers"),
        ("llama", "model.layers"),
        ("gemma2", "model.layers"),
    ],
)
def test_blocks_finds_the_text_decoder(family, path):
    model = tiny.model(family)
    found = blocks(model)
    expected = model.get_submodule(path)
    assert len(found) == n_layers(model) == model.config.get_text_config().num_hidden_layers
    assert all(a is b for a, b in zip(found, expected, strict=False))
    assert d_model(model) == 32


class _Odd(nn.Module):
    """A wrapper whose blocks sit where no known path looks, next to a vision tower of the same depth."""

    def __init__(self, inner):
        super().__init__()
        self.config = inner.config
        self.backbone = nn.Module()
        self.backbone.stack = inner.model.layers
        self.vision_tower = nn.ModuleList(nn.Linear(2, 2) for _ in range(len(inner.model.layers)))


def test_blocks_searches_the_module_tree():
    inner = tiny.model("llama")
    assert [a is b for a, b in zip(blocks(_Odd(inner)), inner.model.layers, strict=True)] == [True] * 3
    bare = nn.Module()
    bare.config = inner.config  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(ValueError, match="decoder blocks"):
        blocks(bare)


def test_describe_carries_gemma4_layer_scalars_and_kv_sharing():
    d = describe(tiny.model("gemma4_mm"))
    assert d["n_layers"] == 4 and d["num_kv_shared_layers"] == 2
    assert d["layer_scalars"] == [0.5, 0.75, 1.0, 1.25]
    assert describe(tiny.model("llama"))["layer_scalars"] is None


@pytest.mark.model
def test_load_cpu_proxy():
    """Qwen3.5-0.8B on the CPU: loads at its pin as the text model, hooks pass their self-test."""
    from curveline import chat
    from curveline.hooks import pad_left, self_test

    model, tok, spec = models.load("qwen3.5-0.8b", device="cpu", dtype="float32")
    assert spec.revision and type(model).__name__ == "Qwen3_5ForCausalLM"
    assert n_layers(model) == model.config.get_text_config().num_hidden_layers
    ids, mask = pad_left([chat.encode(tok, spec, "The capital of France is")], tok.pad_token_id)
    assert self_test(model, ids, mask, layer=n_layers(model) // 2)["passed"]
    with torch.no_grad():
        top = model(input_ids=ids, attention_mask=mask).logits[0, -1].argmax()
    assert "Paris" in tok.decode([int(top)])
