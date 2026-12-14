"""Prompts as the model reads them: chat rendering with thinking off, encoding with exactly one BOS, and character
offsets in the rendered text mapped to token positions.

Conventions
- Chat items go through the tokenizer's own chat template with spec.chat_kwargs (thinking off), then the generation
  prompt gets spec.empty_thought (Gemma 4 it; added only if the template did not write it, trailing whitespace after
  the template's block allowed) and item.prefill; the prompt must then hold the block exactly once.
  template_thought() says whether the template wrote it (exp00 checks that). Raw items (item.text, base models) are
  returned as they are.
- A prefilled tool call (item.meta["prefill_call"] = {"name", "arguments", "open"}; failure_final's report@tool): the
  prefill is the model's own template's rendering of that call after the item's messages, its arguments and then
  `open` = CALL_SENTINEL, cut right before the sentinel, so the next tokens are the value of `open` (call_prefill). It
  must continue the generation prompt exactly, empty thought block included, or render raises; such an item carries no
  prefill of its own.
- Gemma 4's template opens no model turn after a tool result (the call and its result sit inside the model's open
  turn): its generation prompt adds nothing and the prompt ends at "<tool_response|>". There no block is added and
  none may be present; the last message must be a tool result and the template must continue the model's turn right
  where the prompt ends (a closed turn, as from text after a call in `content`, is an error).
- Tokenizers never add special tokens here: a chat template writes its own BOS, raw text gets one prepended. With
  spec.bos there is exactly one BOS, first; a BOS anywhere else is an error (a template BOS plus a prepended one).
- Base checkpoints (spec.base: Gemma-2-9B, Gemma-4-31B, Qwen3.5-9B-Base, Qwen3-8B-Base) read raw text: their task
  items are raw (linepos, abc, months "raw"; prompts.neutral_items and pipeline.qa_rows convert chat prompts), rendered
  as item.text with no template and no chat_kwargs; Qwen base checkpoints get no BOS (spec.bos False, as Simplex's
  use_bos: false for Qwen3-8B-Base). A chat item given to a base model still goes through its template (exp00 records
  what that looks like); no experiment feeds one. Some base tokenizers ship no template at all (Gemma-2-9B:
  has_template False): there exp00 marks chat items n/a, and only raw items can be rendered.
- Token positions are indices into encode(...)'s list, BOS included.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import replace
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


def has_template(tok: Any) -> bool:
    """Whether the tokenizer ships a chat template (Gemma-2-9B base does not; the Qwen base checkpoints do)."""
    return getattr(tok, "chat_template", None) is not None


def _template(tok: Any, spec: ModelSpec, item: Item, add_generation_prompt: bool) -> str:
    """The chat template's own output for a chat item (thinking off via spec.chat_kwargs)."""
    if item.messages is None:
        raise ValueError(f"item {item.id!r} has neither messages nor text")
    messages = item.messages if spec.system_role else merge_system(item.messages)
    return tok.apply_chat_template(
        messages, tools=item.tools, tokenize=False, add_generation_prompt=add_generation_prompt, **spec.chat_kwargs
    )


def _opens_turn(tok: Any, spec: ModelSpec, item: Item, text: str) -> bool:
    """Whether the template's generation prompt (the end of `text`) added anything: False for Gemma 4 after a tool
    result, where the model continues its open turn."""
    bare = _template(tok, spec, item, False)
    if not text.startswith(bare):
        raise ValueError(f"{spec.key}: the generation prompt rewrites the conversation in {item.id!r}")
    return bool(text[len(bare) :].strip())


def _check_open_turn(tok: Any, spec: ModelSpec, item: Item, text: str) -> None:
    """A prompt whose template opened no model turn must end inside the model's open turn after a tool result: an
    assistant message appended there must continue right at the prompt's end, and the prompt holds no block."""
    assert item.messages is not None
    if item.messages[-1]["role"] != "tool":
        raise ValueError(f"{spec.key}: no model turn opened after a {item.messages[-1]['role']} message in {item.id!r}")
    if spec.empty_thought in text:
        raise ValueError(f"{spec.key}: an empty thought block inside the open model turn of {item.id!r}")
    probe = "\x00probe"
    more = replace(item, messages=[*item.messages, {"role": "assistant", "content": probe}])
    if not _template(tok, spec, more, False).startswith(text + probe):
        raise ValueError(f"{spec.key}: {item.id!r} ends outside an open model turn: {text[-80:]!r}")


CALL_SENTINEL = 987654  # the value a prefilled tool call is cut before (call_prefill)


def call_prefill(tok: Any, spec: ModelSpec, item: Item, prompt: str) -> str:
    """The assistant turn's opening for an item with meta["prefill_call"] (module docstring): the text from the end of
    `prompt` (the rendered generation prompt, empty thought block included) to the sentinel in the template's own
    rendering of the call. Raises if that rendering does not continue `prompt` exactly or holds the sentinel other
    than once."""
    pc = item.meta["prefill_call"]
    args = {**(pc.get("arguments") or {}), pc["open"]: CALL_SENTINEL}
    call = {"type": "function", "function": {"name": pc["name"], "arguments": args}}
    more = replace(item, messages=[*item.msgs, {"role": "assistant", "content": "", "tool_calls": [call]}], prefill="")
    full = _template(tok, spec, more, False)
    mark = str(CALL_SENTINEL)
    if full.count(mark) != 1:
        raise ValueError(f"{spec.key}: the sentinel {mark} appears {full.count(mark)} times in {item.id!r}'s call")
    head = full[: full.index(mark)]
    if not head.startswith(prompt):
        at = next(
            (i for i, (a, b) in enumerate(zip(head, prompt, strict=False)) if a != b), min(len(head), len(prompt))
        )
        raise ValueError(f"{spec.key}: the template's {pc['name']!r} call does not continue the generation prompt of "
                         f"{item.id!r}: prompt {prompt[max(0, at - 40) : at + 40]!r} vs call "
                         f"{head[max(0, at - 40) : at + 40]!r}")  # fmt: skip
    return head[len(prompt) :]


def _prefill(tok: Any, spec: ModelSpec, item: Item, text: str) -> str:
    """item.prefill, or the prefilled tool call's opening (call_prefill) for an item with meta["prefill_call"]."""
    if not item.meta.get("prefill_call"):
        return item.prefill
    if item.prefill:
        raise ValueError(f"item {item.id!r} has a prefill_call and a prefill of its own")
    return call_prefill(tok, spec, item, text)


def template_thought(tok: Any, spec: ModelSpec, item: Item) -> bool | None:
    """Whether the chat template itself ends its generation prompt with spec.empty_thought (trailing whitespace
    allowed); None when the spec expects no block, the item is raw text, or the template opens no model turn (after
    a tool result: render adds no block there either)."""
    if not spec.empty_thought or item.text is not None:
        return None
    text = _template(tok, spec, item, True)
    if text.rstrip().endswith(spec.empty_thought):
        return True
    return False if _opens_turn(tok, spec, item, text) else None


def render(tok: Any, spec: ModelSpec, item: Item, *, add_generation_prompt: bool = True) -> str:
    """The prompt text for one item: chat template with thinking off, empty thought block and prefill (chat items), or
    item.text (raw items). Raises if the prompt does not hold the empty thought block exactly once where the template
    opens a model turn, or holds one where it continues the model's turn after a tool result (module docstring); a
    prefilled tool call (meta["prefill_call"]) is cut from the template's own rendering (call_prefill)."""
    if item.text is not None:
        if item.prefill:
            raise ValueError(f"raw item {item.id!r} carries a prefill; put the whole prompt in text")
        return item.text
    text = _template(tok, spec, item, add_generation_prompt)
    if not add_generation_prompt:
        return text
    if spec.empty_thought:
        if not text.rstrip().endswith(spec.empty_thought):
            if not _opens_turn(tok, spec, item, text):
                _check_open_turn(tok, spec, item, text)
                return text + _prefill(tok, spec, item, text)
            text += spec.empty_thought
        if text.count(spec.empty_thought) != 1:
            raise ValueError(f"{spec.key}: {text.count(spec.empty_thought)} empty thought blocks in {item.id!r}")
    return text + _prefill(tok, spec, item, text)


def wants_bos(tok: Any) -> bool:
    """Whether the tokenizer puts a BOS first when asked for special tokens: its habit, recorded for reference only.
    It never decides a BOS here (spec.bos does): Gemma 4's tokenizer adds none although the model needs one."""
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
