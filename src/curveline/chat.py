"""Prompts as the model reads them: chat rendering with thinking off, encoding with exactly one BOS, and character
offsets in the rendered text mapped to token positions.

Conventions
- Chat items go through the tokenizer's own chat template with spec.chat_kwargs (thinking off), then the generation
  prompt gets spec.empty_thought (Gemma 4 it; added only if the template did not write it, trailing whitespace after
  the template's block allowed) and item.prefill; the prompt must then hold the block exactly once.
  template_thought() says whether the template wrote it (exp00 checks that). Raw items (item.text, base models) are
  returned as they are.
- Tokenizers never add special tokens here: a chat template writes its own BOS, raw text gets one prepended. With
  spec.bos there is exactly one BOS, first; a BOS anywhere else is an error (a template BOS plus a prepended one).
- Base checkpoints (spec.base: Gemma-2-9B, Gemma-4-31B, Qwen3.5-9B-Base, Qwen3-8B-Base) read raw text: their task
  items are raw (linepos, abc, months "raw"; prompts.neutral_items and pipeline.qa_rows convert chat prompts), rendered
  as item.text with no template and no chat_kwargs; Qwen base checkpoints get no BOS (spec.bos False, as Simplex's
  use_bos: false for Qwen3-8B-Base). A chat item given to a base model still goes through its template (exp00 records
  what that looks like); no experiment feeds one.
- Token positions are indices into encode(...)'s list, BOS included.
"""

from __future__ import annotations

from bisect import bisect_right
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from curveline.models import ModelSpec
    from curveline.tasks.base import Item


def merge_system(messages: list[dict]) -> list[dict]:
    """Messages for a template without a system role (Gemma 2): a leading system message goes into the first user
    turn as "<system>\\n\\n<user>"."""
    if not messages or messages[0]["role"] != "system":
        return messages
    system, rest = messages[0], messages[1:]
    if any(m["role"] == "system" for m in rest):
        raise ValueError("only a leading system message can be merged into the first user turn")
    if not rest or rest[0]["role"] != "user":
        raise ValueError(f"a system message must be followed by a user turn, got {[m['role'] for m in messages]}")
    first = {**rest[0], "content": f"{system['content']}\n\n{rest[0]['content']}"}
    return [first, *rest[1:]]


def _template(tok: Any, spec: ModelSpec, item: Item, add_generation_prompt: bool) -> str:
    """The chat template's own output for a chat item (thinking off via spec.chat_kwargs)."""
    if item.messages is None:
        raise ValueError(f"item {item.id!r} has neither messages nor text")
    messages = item.messages if spec.system_role else merge_system(item.messages)
    return tok.apply_chat_template(
        messages, tools=item.tools, tokenize=False, add_generation_prompt=add_generation_prompt, **spec.chat_kwargs
    )


def template_thought(tok: Any, spec: ModelSpec, item: Item) -> bool | None:
    """Whether the chat template itself ends its generation prompt with spec.empty_thought (trailing whitespace
    allowed); None when the spec expects no block or the item is raw text."""
    if not spec.empty_thought or item.text is not None:
        return None
    return _template(tok, spec, item, True).rstrip().endswith(spec.empty_thought)


def render(tok: Any, spec: ModelSpec, item: Item, *, add_generation_prompt: bool = True) -> str:
    """The prompt text for one item: chat template with thinking off, empty thought block and prefill (chat items), or
    item.text (raw items). Raises if the prompt does not hold the empty thought block exactly once."""
    if item.text is not None:
        if item.prefill:
            raise ValueError(f"raw item {item.id!r} carries a prefill; put the whole prompt in text")
        return item.text
    text = _template(tok, spec, item, add_generation_prompt)
    if not add_generation_prompt:
        return text
    if spec.empty_thought:
        if not text.rstrip().endswith(spec.empty_thought):
            text += spec.empty_thought
        if text.count(spec.empty_thought) != 1:
            raise ValueError(f"{spec.key}: {text.count(spec.empty_thought)} empty thought blocks in {item.id!r}")
    return text + item.prefill


def wants_bos(tok: Any) -> bool:
    """Whether the tokenizer puts a BOS first when asked for special tokens (Gemma yes, Qwen no): spec.bos for a
    tokenizer without a spec (generate.py's string inputs)."""
    bos = tok.bos_token_id
    return bos is not None and tok("a", add_special_tokens=True)["input_ids"][:1] == [bos]


def encode_with_offsets(tok: Any, text: str, bos: bool) -> tuple[list[int], list[tuple[int, int]]]:
    """Token ids of `text` and each token's (start, end) character span; a prepended BOS gets (0, 0)."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    spans = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
    if not bos:
        return ids, spans
    if tok.bos_token_id is None:
        raise ValueError("a BOS is required but the tokenizer has none")
    if tok.bos_token_id in ids[1:]:
        raise ValueError(f"BOS inside the text at token {ids.index(tok.bos_token_id, 1)}: {text[:80]!r}")
    if not ids or ids[0] != tok.bos_token_id:
        ids, spans = [tok.bos_token_id, *ids], [(0, 0), *spans]
    return ids, spans


def encode(tok: Any, spec: ModelSpec, text: str) -> list[int]:
    """Token ids as the model reads `text`: exactly one BOS first when spec.bos, no special tokens added otherwise."""
    return encode_with_offsets(tok, text, spec.bos)[0]


def locate(tok: Any, spec: ModelSpec, text: str, char_offsets: dict[str, int]) -> dict[str, int]:
    """Token position (index into encode(...)) of each character offset: the token whose span contains it, or, for a
    character no span covers (whitespace some tokenizers trim from spans), the next token."""
    _, spans = encode_with_offsets(tok, text, spec.bos)
    real = [(s, e, i) for i, (s, e) in enumerate(spans) if e > s]
    starts = [s for s, _, _ in real]
    out = {}
    for name, c in char_offsets.items():
        if not 0 <= c < len(text):
            raise ValueError(f"marker {name!r}: offset {c} outside the text (length {len(text)})")
        k = bisect_right(starts, c) - 1
        if k >= 0 and c < real[k][1]:
            out[name] = real[k][2]
        elif k + 1 < len(real):
            out[name] = real[k + 1][2]
        else:
            raise ValueError(f"marker {name!r}: no token at or after character {c}")
    return out
