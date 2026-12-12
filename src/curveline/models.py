"""The models this project runs: the MODELS registry, loading at a pinned revision, and where the decoder blocks are.

Conventions
- Layer l is the output of decoder block l, 0-based (hooks.py); blocks(model) finds the blocks whatever the wrapper
  (causal LM, multimodal LM with a language_model inside).
- Revisions are pinned by scripts/prefetch.py into configs/revisions.json; load() refuses a model that is not pinned.
- Qwen3.5/3.6/3.8 checkpoints are multimodal; AutoModelForCausalLM loads their text model only (all we need). Gemma 4
  loads through its multimodal class, whose decoder sits at model.language_model.
- Every model load passes use_kernels=False (LOAD_KWARGS): transformers >= 5.25 defaults to True and swaps in Hub
  kernels fetched at load time, code no pin covers, which could change the numbers between boxes. Every
  from_pretrained of a model goes through _from_pretrained (tests/test_pins.py checks it).
- Gemma-2-9B loads with eager attention (spec.attn_implementation): it caps its attention logits (softcap 50), which
  the default SDPA kernel ignores; every other model keeps transformers' default (Gemma 4 has no attention softcap).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
from torch import nn

REVISIONS = Path(__file__).resolve().parents[2] / "configs" / "revisions.json"
LOADERS = {
    "causal": ("AutoModelForCausalLM",),
    "multimodal": ("AutoModelForImageTextToText", "AutoModelForMultimodalLM", "Gemma4ForConditionalGeneration"),
}
# Where the decoder blocks live, most specific first; blocks() searches the module tree if none matches.
BLOCK_PATHS = (
    "model.language_model.layers",
    "model.layers",
    "language_model.model.layers",
    "language_model.layers",
    "model.decoder.layers",
    "transformer.h",
    "layers",
)
NOT_TEXT = ("vision", "visual", "audio", "encoder")


@dataclass(frozen=True)
class ModelSpec:
    """How to load and prompt one checkpoint. Fields beyond repo/revision only change how prompts are rendered."""

    key: str
    repo: str
    revision: str | None  # None until pinned by scripts/prefetch.py (configs/revisions.json)
    family: str  # "qwen3_5" | "qwen3" | "nanbeige" | "gemma4" | "gemma2" | "llama"
    base: bool  # base checkpoint (raw text) vs chat
    dtype: str = "bfloat16"
    loader: str = "causal"  # "causal" | "multimodal"
    chat_kwargs: dict[str, Any] = field(default_factory=dict)  # passed to apply_chat_template (thinking off)
    empty_thought: str = ""  # Gemma 4 it: the empty thought block, kept in the prompt with thinking off
    bos: bool = True  # the model wants exactly one BOS first
    system_role: bool = True  # Gemma 2 has none: system text goes into the first user turn
    hybrid: bool = False  # Qwen3.5/3.6/3.8/4 gated-DeltaNet (linear-attention) layers
    attn_implementation: str | None = None  # passed to from_pretrained when set (Gemma 2: "eager", for its softcap)


GEMMA4_EMPTY_THOUGHT = "<|channel>thought\n<channel|>"

MODELS: dict[str, ModelSpec] = {
    s.key: s
    for s in (
        # Primary (same architecture and tokenizer vocabulary as Qwen3.6-27B; its chat template differs, see
        # docs/DECISIONS.md).
        ModelSpec(key="qwen3.8-27b", repo="Qwen/Qwen3.8-27B", revision=None, family="qwen3_5", base=False,
                  chat_kwargs={"enable_thinking": False}, bos=False, hybrid=True),
        # The earlier primary: kept registered for its day-1 runs (a comparison only, in no plan).
        ModelSpec(key="qwen3.6-27b", repo="Qwen/Qwen3.6-27B", revision=None, family="qwen3_5", base=False,
                  chat_kwargs={"enable_thinking": False}, bos=False, hybrid=True),
        # Next model if Qwen3.8-27B fails Gate B; registered and pinned only, in no plan, never run, and not supported
        # as is. Card: 35B total / 3B active MoE (8 routed + 1 shared of 256 experts), 40 layers, d_model 2048, layout
        # 10 x (3 x gated DeltaNet + 1 x Qwen Sparse Attention), a 20B n-gram embedding and 2B MTP. AutoModelForCausalLM
        # maps qwen4_moe to its text model (transformers 5.26). Blockers before its turn (docs/DECISIONS.md): a gated
        # residual of 4 branches (the single-direction hooks may not apply), a custom-code tiktoken tokenizer
        # (trust_remote_code; tokenizer() and this family's tool-call format unchecked), no
        # Qwen4MoeForConditionalGeneration in the pinned vLLM 0.34, memory (113.6 GB of weights) unchecked.
        ModelSpec(key="qwen4-35b-a3b", repo="Qwen/Qwen4-35B-A3B", revision=None, family="qwen3_5", base=False,
                  chat_kwargs={"enable_thinking": False}, bos=False, hybrid=True),
        # Replication (Gate D): Nanbeige4.3-33B, a dense LlamaForCausalLM (52 layers, d_model 7168, 56 query / 8 KV
        # heads of 128, every layer full attention; no remote code) with a Qwen-style chat template, so its family
        # "nanbeige" reads Qwen's turn and tool-call markers (readouts.END_OF_TURN, TOOL_CALL). Its BOS token is
        # <|im_start|>, which opens every turn: bos=False (the template writes the first one; chat.encode would reject
        # the later ones as a BOS inside the text). With no system message its template writes a default Chinese
        # identity system prompt (with tools: a Chinese tool-use one), kept as the model's own rendering
        # (docs/DECISIONS.md).
        ModelSpec(key="nanbeige4.3-33b", repo="Nanbeige/Nanbeige4.3-33B", revision=None, family="nanbeige",
                  base=False, chat_kwargs={"enable_thinking": False}, bos=False),
        # Third model (phase 2): Gemma 4 31B, instruction-tuned and base.
        ModelSpec(key="gemma-4-31b-it", repo="google/gemma-4-31B-it", revision=None, family="gemma4", base=False,
                  loader="multimodal", chat_kwargs={"enable_thinking": False}, empty_thought=GEMMA4_EMPTY_THOUGHT),
        ModelSpec(key="gemma-4-31b", repo="google/gemma-4-31B", revision=None, family="gemma4", base=True,
                  loader="multimodal"),
        # Iteration (+ base) and the CPU proxy.
        ModelSpec(key="qwen3.5-9b", repo="Qwen/Qwen3.5-9B", revision=None, family="qwen3_5", base=False,
                  chat_kwargs={"enable_thinking": False}, bos=False, hybrid=True),
        ModelSpec(key="qwen3.5-9b-base", repo="Qwen/Qwen3.5-9B-Base", revision=None, family="qwen3_5", base=True,
                  bos=False, hybrid=True),
        ModelSpec(key="qwen3.5-0.8b", repo="Qwen/Qwen3.5-0.8B", revision=None, family="qwen3_5", base=False,
                  chat_kwargs={"enable_thinking": False}, bos=False, hybrid=True),
        # Line-position controls: Gemma-2-9B (Simplex's prose spiral) and Qwen3-8B-Base, the checkpoint Simplex's code
        # runs as "Qwen3-8B" (models.yaml: Qwen/Qwen3-8B-Base, use_bos false). Base models read raw text only.
        ModelSpec(key="gemma-2-9b", repo="google/gemma-2-9b", revision=None, family="gemma2", base=True,
                  system_role=False, attn_implementation="eager"),
        ModelSpec(key="qwen3-8b-base", repo="Qwen/Qwen3-8B-Base", revision=None, family="qwen3", base=True,
                  bos=False),
        # Refusal scorer (exp08, through vLLM only): a classifier with its own template, no thinking switch.
        ModelSpec(key="qwen3guard-gen-0.6b", repo="Qwen/Qwen3Guard-Gen-0.6B", revision=None, family="qwen3",
                  base=False, bos=False),
        # Second harm rating (exp08 mode "harm", HF only): the same prompt-only P(Unsafe) + P(Controversial) from the
        # 4B guard, whose agreement with the 0.6B's (Spearman, bin agreement) the refusal level reports; same template.
        ModelSpec(key="qwen3guard-gen-4b", repo="Qwen/Qwen3Guard-Gen-4B", revision=None, family="qwen3",
                  base=False, bos=False),
    )
}  # fmt: skip
GUARD = "qwen3guard-gen-0.6b"  # the refusal scorer's key: pinned by `make prefetch`, never steered
GUARD_4B = "qwen3guard-gen-4b"  # the second harm rating's key (refusal levels only), never steered


def revisions(path: Path = REVISIONS) -> dict[str, str]:
    """Pinned revisions by model key (configs/revisions.json; empty before the first prefetch)."""
    return json.loads(path.read_text()) if path.exists() else {}


def pinned(key: str, path: Path | None = None) -> ModelSpec:
    """MODELS[key] with its revision from configs/revisions.json (None if not pinned yet)."""
    if key not in MODELS:
        raise ValueError(f"unknown model {key!r}; one of {sorted(MODELS)}")
    return replace(MODELS[key], revision=revisions(path or REVISIONS).get(key))


def tokenizer(spec: ModelSpec) -> Any:
    """The checkpoint's tokenizer at spec.revision, padding on the left (hooks.py's convention)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


LOAD_KWARGS: dict[str, Any] = {"use_kernels": False}  # no Hub kernels (transformers >= 5.25 defaults to them)


def load_kwargs(spec: ModelSpec, device: str = "cuda", dtype: str | None = None) -> dict[str, Any]:
    """from_pretrained arguments for a pinned spec: revision, dtype, device map, LOAD_KWARGS and, where the spec sets
    one, its attention implementation (Gemma 2: eager)."""
    attn = {"attn_implementation": spec.attn_implementation} if spec.attn_implementation else {}
    return {
        "revision": spec.revision,
        "dtype": _dtype(dtype or spec.dtype),
        "device_map": device,
        **attn,
        **LOAD_KWARGS,
    }


def load(key: str, device: str = "cuda", dtype: str | None = None) -> tuple[Any, Any, ModelSpec]:
    """(model in eval mode, tokenizer, pinned spec) for a registry key, at its pinned revision."""
    spec = pinned(key)
    if spec.revision is None:
        raise ValueError(f"{key} is not pinned in {REVISIONS}: run `make prefetch MODEL={key}` first")
    model = _from_pretrained(spec, load_kwargs(spec, device, dtype)).eval()
    expected = model.config.get_text_config().num_hidden_layers
    if n_layers(model) != expected:
        raise ValueError(f"{key}: found {n_layers(model)} decoder blocks, config says {expected}")
    return model, tokenizer(spec), spec


def _dtype(name: str) -> torch.dtype:
    dtypes = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    if name not in dtypes:
        raise ValueError(f"dtype must be one of {list(dtypes)}, got {name!r}")
    return dtypes[name]


def _from_pretrained(spec: ModelSpec, kwargs: dict[str, Any]) -> Any:
    """Load with the first class of spec.loader that this transformers has and that takes the checkpoint's config;
    LOAD_KWARGS always apply (use_kernels=False)."""
    kwargs = {**kwargs, **LOAD_KWARGS}
    import transformers

    if spec.loader not in LOADERS:
        raise ValueError(f"loader must be one of {list(LOADERS)}, got {spec.loader!r}")
    errors = []
    for name in LOADERS[spec.loader]:
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        try:
            return cls.from_pretrained(spec.repo, **kwargs)
        except ValueError as e:  # an Auto class without a mapping for this config: try the next
            errors.append(f"{name}: {e}")
    raise ValueError(f"no {spec.loader} class loads {spec.repo}: {errors}")


def _text_config(model: Any) -> Any:
    return model.config.get_text_config()


def _attr(obj: Any, path: str) -> Any:
    for part in path.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def blocks(model: nn.Module) -> list[nn.Module]:
    """The text decoder's blocks, in order, whatever the wrapper path (BLOCK_PATHS, else a search of the module tree
    for the one ModuleList of num_hidden_layers blocks outside vision/audio towers)."""
    n = _text_config(model).num_hidden_layers
    for path in BLOCK_PATHS:
        found = _attr(model, path)
        if isinstance(found, nn.ModuleList) and len(found) >= n:
            return list(found)[:n]
    lists = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, nn.ModuleList) and len(mod) == n and not any(k in name for k in NOT_TEXT)
    ]
    if len(lists) != 1:
        raise ValueError(
            f"{type(model).__name__}: expected one list of {n} decoder blocks, found {[k for k, _ in lists]}"
        )
    return list(lists[0][1])


def n_layers(model: nn.Module) -> int:
    return len(blocks(model))


def d_model(model: nn.Module) -> int:
    return int(_text_config(model).hidden_size)


def describe(model: nn.Module) -> dict[str, Any]:
    """Architecture facts a run manifest should carry: class, sizes, layer types, Gemma 4's KV-shared tail and
    per-layer layer_scalar (hooks read after that multiply)."""
    cfg = _text_config(model)
    scalars = [float(b.get_buffer("layer_scalar")) for b in blocks(model) if hasattr(b, "layer_scalar")]
    return {
        "class": type(model).__name__,
        "n_layers": n_layers(model),
        "d_model": d_model(model),
        "layer_types": getattr(cfg, "layer_types", None),
        "num_kv_shared_layers": getattr(cfg, "num_kv_shared_layers", None),
        "layer_scalars": scalars or None,
        "final_logit_softcapping": getattr(cfg, "final_logit_softcapping", None),
    }
