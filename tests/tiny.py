"""Tiny local stand-ins for tests: tokenizers trained in memory with Qwen-, Gemma 4- and Gemma 2-like chat templates,
and randomly initialised transformers built from configs. Nothing is downloaded."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import torch

SPECIAL = [
    "<pad>", "<eos>", "<bos>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
    "<tool_response>", "</tool_response>", "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<start_of_turn>",
    "<end_of_turn>",
]  # fmt: skip
CORPUS = [
    "You have a budget of 5 tool calls. How many tool calls do you have left? Answer with a number.",
    "The capital of France is Paris. List the planets of the solar system in order: Mercury, Venus, Earth, Mars.",
    'system user assistant model tool {"name": "lookup", "arguments": {"key": "a"}} answer: 0 1 2 3 4 5 6 7 8 9',
    "thought channel Answer: Be brief. Lookup the next pointer and stop when done.",
]

# Qwen-like: tools in the system turn, <tool_call> JSON in assistant turns, tool results as <tool_response> user turns,
# an empty think block in the generation prompt when thinking is off. Echoes preserve_thinking when given.
QWEN_TEMPLATE = """
{%- if preserve_thinking is defined %}[preserve_thinking={{ preserve_thinking }}]{% endif %}
{%- if tools %}<|im_start|>system
{% if messages[0].role == 'system' %}{{ messages[0].content }}

{% endif %}# Tools
{% for tool in tools %}{{ tool | tojson }}
{% endfor %}<|im_end|>
{% elif messages[0].role == 'system' %}<|im_start|>system
{{ messages[0].content }}<|im_end|>
{% endif %}
{%- for m in messages %}
{%- if m.role == 'user' %}<|im_start|>user
{{ m.content }}<|im_end|>
{% elif m.role == 'assistant' %}<|im_start|>assistant
{{ m.content or '' }}
{%- for tc in m.tool_calls or [] %}{% set f = tc.function if tc.function is defined else tc %}<tool_call>
{"name": "{{ f.name }}", "arguments": {{ f.arguments | tojson }}}
</tool_call>{% endfor %}<|im_end|>
{% elif m.role == 'tool' %}<|im_start|>user
<tool_response>
{{ m.content }}
</tool_response><|im_end|>
{% endif %}
{%- endfor %}
{%- if add_generation_prompt %}<|im_start|>assistant
{% if enable_thinking is defined and enable_thinking is false %}<think>

</think>

{% endif %}{% endif %}"""

# Gemma 4-like: the template writes BOS; with EMIT_THOUGHT the generation prompt already carries the empty thought.
GEMMA4_TEMPLATE = """{{ bos_token }}
{%- for m in messages %}<|turn>{{ 'model' if m.role == 'assistant' else m.role }}
{{ m.content | trim }}<turn|>
{% endfor %}
{%- if add_generation_prompt %}<|turn>model
{% if EMIT_THOUGHT and enable_thinking is defined and enable_thinking is false %}<|channel>thought
<channel|>{% endif %}{% endif %}"""

# Gemma 2-like: no system role.
GEMMA2_TEMPLATE = """{{ bos_token }}
{%- if messages[0].role == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}
{%- for m in messages %}<start_of_turn>{{ 'model' if m.role == 'assistant' else m.role }}
{{ m.content | trim }}<end_of_turn>
{% endfor %}
{%- if add_generation_prompt %}<start_of_turn>model
{% endif %}"""


@cache
def _trained() -> Any:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tk.train_from_iterator(CORPUS * 4, trainer)
    return tk


GEMMA4_HUB = Path(__file__).parent / "fixtures" / "gemma4_chat_template.jinja"  # the real template's turn logic
GEMMA4_TOOL_TOKENS = ["<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", "<|tool>", "<tool|>"]


def tokenizer(kind: str) -> Any:
    """A fast tokenizer with offsets: kind "qwen" (no BOS), "gemma4" (BOS, template writes it; "gemma4_thought" also
    emits the empty thought; "gemma4_hub" has the real template's turn and tool logic and Gemma 4's tool tokens;
    "gemma4_nobos" knows its BOS but, like the Hub Gemma 4 tokenizer, adds none with add_special_tokens) or "gemma2"
    (BOS, no system role; "gemma2_base" has no chat template at all, like google/gemma-2-9b)."""
    from tokenizers import Tokenizer, processors
    from transformers import PreTrainedTokenizerFast

    tk = Tokenizer.from_str(_trained().to_str())
    bos = kind != "qwen"
    post: list[Any] = [processors.ByteLevel(trim_offsets=False)]
    if bos and kind != "gemma4_nobos":
        post.append(
            processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", tk.token_to_id("<bos>"))])
        )
    tk.post_processor = processors.Sequence(post)
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        bos_token="<bos>" if bos else None,
        eos_token="<|im_end|>" if kind == "qwen" else "<eos>",
        pad_token="<pad>",
        padding_side="left",
    )
    templates = {
        "qwen": QWEN_TEMPLATE,
        "gemma4": GEMMA4_TEMPLATE.replace("EMIT_THOUGHT", "false"),
        "gemma4_nobos": GEMMA4_TEMPLATE.replace("EMIT_THOUGHT", "false"),
        "gemma4_thought": GEMMA4_TEMPLATE.replace("EMIT_THOUGHT", "true"),
        "gemma2": GEMMA2_TEMPLATE,
    }
    if kind == "gemma4_hub":
        tok.add_special_tokens({"additional_special_tokens": GEMMA4_TOOL_TOKENS})  # pyright: ignore[reportArgumentType]
        tok.chat_template = GEMMA4_HUB.read_text()
        return tok
    tok.chat_template = None if kind == "gemma2_base" else templates[kind]
    return tok


VOCAB = _trained().get_vocab_size()  # the tiny models share the tiny tokenizers' vocabulary


def _quiet() -> None:
    import transformers

    transformers.logging.set_verbosity_error()
    warnings.filterwarnings("ignore", message=".*Triton.*")


def qwen35() -> Any:
    """Qwen3.5 text model: one gated-DeltaNet (linear-attention) layer, one full-attention layer, twice."""
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    cfg = Qwen3_5TextConfig(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
        linear_value_head_dim=8, layer_types=["linear_attention", "full_attention"] * 2, max_position_embeddings=256,
        pad_token_id=0, eos_token_id=1,
    )  # fmt: skip
    return Qwen3_5ForCausalLM(cfg)


def _gemma4_text(**kw: Any) -> Any:
    from transformers import Gemma4TextConfig

    return Gemma4TextConfig(**{
        "vocab_size": VOCAB, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 4,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "hidden_size_per_layer_input": 8,
        "vocab_size_per_layer_input": VOCAB, "layer_types": ["sliding_attention", "full_attention"] * 2,
        "sliding_window": 8, "max_position_embeddings": 256, "num_kv_shared_layers": 2, "final_logit_softcapping": 30.0,
        "pad_token_id": 0, "bos_token_id": 2, "eos_token_id": 1, **kw,
    })  # fmt: skip


def _scaled(model: Any) -> Any:
    """Non-trivial layer_scalar values, so a hook before the multiply would read the wrong thing."""
    from curveline.models import blocks

    for i, b in enumerate(blocks(model)):
        b.get_buffer("layer_scalar").fill_(0.5 + 0.25 * i)
    return model


def gemma4() -> Any:
    """Gemma 4 text model with a KV-shared tail (layers 2-3) and per-layer inputs."""
    from transformers import Gemma4ForCausalLM

    return _scaled(Gemma4ForCausalLM(_gemma4_text()))


def gemma4_w16() -> Any:
    """gemma4 with a 16-token sliding window (suffixes longer than the window, starting mid-window)."""
    from transformers import Gemma4ForCausalLM

    return _scaled(Gemma4ForCausalLM(_gemma4_text(sliding_window=16)))


def gemma4_mm() -> Any:
    """Gemma 4 through its multimodal class, as load() builds it: the decoder at model.language_model."""
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4VisionConfig

    vision = Gemma4VisionConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
        head_dim=8,
    )  # fmt: skip
    cfg = Gemma4Config(text_config=_gemma4_text().to_dict(), vision_config=vision.to_dict(), audio_config=None)
    return _scaled(Gemma4ForConditionalGeneration(cfg))


def qwen35_mm() -> Any:
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    text = qwen35().config.to_dict()
    vision = {"depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2, "out_hidden_size": 32,
              "patch_size": 2, "temporal_patch_size": 1, "spatial_merge_size": 1}  # fmt: skip
    return Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=text, vision_config=vision))


def llama() -> Any:
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2,
        num_key_value_heads=1, max_position_embeddings=256, pad_token_id=0, bos_token_id=2, eos_token_id=1,
    )  # fmt: skip
    return LlamaForCausalLM(cfg)


def gemma2() -> Any:
    from transformers import Gemma2Config, Gemma2ForCausalLM

    cfg = Gemma2Config(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, max_position_embeddings=256, sliding_window=8, pad_token_id=0,
        bos_token_id=2, eos_token_id=1,
    )  # fmt: skip
    return Gemma2ForCausalLM(cfg)


# Ling's text_config keys, tiny (tests/test_ling.py also writes them into a checkpoint's config.json)
BAILING = dict(
    vocab_size=VOCAB, hidden_size=32, intermediate_size=64, moe_intermediate_size=16, num_hidden_layers=6,
    num_attention_heads=2, num_key_value_heads=2, head_dim=16, kv_lora_rank=16, qk_rope_head_dim=8, qk_nope_head_dim=16,
    v_head_dim=16, num_experts=8, num_experts_per_tok=2, n_group=2, topk_group=1, first_k_dense_replace=1,
    layer_group_size=3, expert_swiglu_limit_list=[0, 0, 0, 0, 4, 4], share_expert_swiglu_limit_list=[0, 0, 0, 0, 5, 5],
    num_nextn_predict_layers=0, max_position_embeddings=256, pad_token_id=0, eos_token_id=1,
)  # fmt: skip


def bailing() -> Any:
    """Ling's decoder as models.load builds it (transformers' native bailing_hybrid): Kimi Delta Attention layers with
    a gated MLA layer every third (Ling: every sixth), a dense first layer, then routed experts (8, 2 active, group
    routing) and a shared one, SwiGLU limits on the last two layers (Ling: the last seven)."""
    from transformers import BailingHybridConfig, BailingHybridForCausalLM

    return BailingHybridForCausalLM(BailingHybridConfig(**BAILING))


BUILDERS: dict[str, Callable[[], Any]] = {"qwen3_5": qwen35, "gemma4": gemma4, "llama": llama, "gemma2": gemma2}


@cache
def model(name: str, dtype: torch.dtype = torch.float32) -> Any:
    """A tiny model by family (BUILDERS, plus "gemma4_mm", "qwen3_5_mm", "gemma4_w16", "bailing_hybrid"), seeded, eval
    mode, cached per session."""
    _quiet()
    torch.manual_seed(0)
    builders = {**BUILDERS, "gemma4_mm": gemma4_mm, "qwen3_5_mm": qwen35_mm, "gemma4_w16": gemma4_w16,
                "bailing_hybrid": bailing}  # fmt: skip
    return builders[name]().to(dtype).eval()


def batch(seed: int = 0, lengths: tuple[int, ...] = (7, 11, 9)) -> tuple[torch.Tensor, torch.Tensor]:
    """A left-padded batch of random token ids (no special ids)."""
    from curveline.hooks import pad_left

    g = torch.Generator().manual_seed(seed)
    seqs = [torch.randint(20, VOCAB, (n,), generator=g).tolist() for n in lengths]
    return pad_left(seqs, pad_id=0)
