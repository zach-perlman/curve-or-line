"""A minimal batched tool loop for free generation: over-budget rates and steered call counts on budget items.

Each step renders an episode's messages with chat.render (the model's own template, thinking off), generates until
the end of the first tool call or the end of the turn, parses the call, runs the item's deterministic local tool and
appends {"role": "assistant", "tool_calls": [...]} and {"role": "tool"} messages. Text the model wrote before the call
is the tool-call message's content (Qwen: rendered before the call), except for Gemma 4, whose template renders content
after the tool results and closes the turn there, leaving the next prompt outside any model turn: there it is a
separate assistant message before the tool-call message, which the template continues in the same model turn
(`text<|tool_call>...<tool_response|>`, as the model wrote it, minus surrounding whitespace). An episode ends at a
final answer (a turn without a tool call), at max_steps, or (stop_over_budget) at the first call past the budget.

Conventions
- Tool-call formats; parse_tool_call accepts all of them, with or without the special markers (a decode that skips
  special tokens can drop them):
    Qwen3.5/3.6/3.8  <tool_call>\\n<function=NAME>\\n<parameter=KEY>\\nVALUE\\n</parameter>\\n</function>\\n</tool_call>
    Qwen3            <tool_call>\\n{"name": NAME, "arguments": {...}}\\n</tool_call>
    Gemma 4          <|tool_call>call:NAME{KEY:<|"|>VALUE<|"|>}<tool_call|>
    Ling-3.2-air     <tool_call>NAME\\n<arg_key>KEY</arg_key>\\n<arg_value>VALUE</arg_value>\\n</tool_call> (inside the
                     markers only)
- Every parsed call counts against the budget, malformed or not (the model spent a call); it gets an error result.
- Tools (tool_env): pointer chains and the fictional multi-hop KB of tasks/budget.py, continued past the
  transcript's k calls by a generator seeded with the item id (so every run and arm sees the same world). Repeated
  lookups return the transcript's own results; unknown keys and tools return an error string. Other variants (the
  competing check's two trails) have no local tool and are refused.
- Live and used_only cues get a fresh counter block after every executed call, as in the transcript (remaining can go
  negative after the budget is spent: the counter reports, it does not clamp).
- edits_for(rows) gets indices into `items` and returns their edits written for each item's ORIGINAL prompt, with
  negative starts counted from its end (as for generate.generate; start=0 edits every position). At later steps a
  negative start is re-anchored to the same prompt token, or to the first token the template renders differently
  from the original prompt (Qwen drops the empty think block of earlier assistant turns), so the edit stays on from
  there through every later prompt and generated position.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor

from curveline import chat, generate, readouts
from curveline.tasks import budget

if TYPE_CHECKING:
    from curveline.hooks import Edit
    from curveline.models import ModelSpec
    from curveline.tasks.base import Item

PARSE_ERROR = "Error: the tool call could not be parsed."
GEMMA_RESPONSE = "<|tool_response>"  # Gemma 4 writes this after a call for the engine to fill in: a stop string


@dataclass
class ToolCall:
    name: str
    arguments: dict
    prefix: str = ""  # text the model wrote before the call
    malformed: bool = False


# ---------------------------------------------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------------------------------------------

_XML_FUNCTION = re.compile(r"<function=([^>\s]*)>(.*?)(?:</function>|$)", re.S)
_XML_PARAMETER = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?(?:</parameter>|(?=<parameter=)|$)", re.S)
_GEMMA_CALL = re.compile(r"(?:<\|tool_call>)?call:([A-Za-z_][\w.\-]*)\{(.*)\}", re.S)
_GEMMA_ARG = re.compile(r'([A-Za-z_]\w*):(?:<\|"\|>(.*?)<\|"\|>|([^,}]*))', re.S)
_QWEN_START, _QWEN_END = "<tool_call>", "</tool_call>"
_LING_CALL = re.compile(r"\s*([A-Za-z_][\w.\-]*)[ \t]*(?:\n|$)(.*)", re.S)  # the name alone on the call's first line
_LING_ARG = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)(?:</arg_value>|$)", re.S)


def _value(s: str) -> Any:
    s = s.strip()
    try:
        return json.loads(s) if s[:1] in "[{0123456789-" or s in ("true", "false", "null") else s
    except json.JSONDecodeError:
        return s


def _json_call(text: str, prefix: str) -> ToolCall | None:
    """{"name": ..., "arguments": {...}} at the start of `text` (arguments may be a JSON string)."""
    try:
        obj, _ = json.JSONDecoder().raw_decode(text.strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        args = _value(args)
    return ToolCall(obj["name"], args if isinstance(args, dict) else {}, prefix, malformed=not isinstance(args, dict))


def _xml_call(text: str, prefix: str) -> ToolCall | None:
    m = _XML_FUNCTION.search(text)
    if m is None:
        return None
    args = {k: _value(v) for k, v in _XML_PARAMETER.findall(m.group(2))}
    return ToolCall(m.group(1), args, prefix, malformed=not m.group(1))


def _ling_call(text: str, prefix: str) -> ToolCall | None:
    """Ling's "NAME\\n<arg_key>K</arg_key>\\n<arg_value>V</arg_value>..." (the text inside its call markers)."""
    m = _LING_CALL.match(text)
    if m is None:
        return None
    return ToolCall(m.group(1), {k.strip(): _value(v) for k, v in _LING_ARG.findall(m.group(2))}, prefix)


def parse_tool_call(text: str) -> ToolCall | None:
    """The first tool call in a generated turn (module docstring), or None for a final answer."""
    i = text.find(_QWEN_START)
    if i >= 0:
        inner = text[i + len(_QWEN_START) :].split(_QWEN_END)[0]
        if "<function=" in inner:
            call = _xml_call(inner, text[:i])
        elif inner.lstrip().startswith("{"):
            call = _json_call(inner, text[:i])
        else:
            call = _ling_call(inner, text[:i])
        return call or ToolCall("", {}, text[:i], malformed=True)
    i = text.find("<function=")
    if i >= 0:
        return _xml_call(text[i:], text[:i])
    m = _GEMMA_CALL.search(text)
    if m:
        args = {k: (q if q is not None and q != "" else _value(b)) for k, q, b in _GEMMA_ARG.findall(m.group(2))}
        return ToolCall(m.group(1), args, text[: m.start()])
    if text.lstrip().startswith("{"):
        return _json_call(text, "")
    return None


# ---------------------------------------------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------------------------------------------


def _seed(item_id: str) -> int:
    return int.from_bytes(hashlib.sha256(item_id.encode()).digest()[:8], "little")


def _strip_cue(content: str) -> str:
    """A tool result without the counter block or prompting-arm note appended after it."""
    return re.split(r"\n\n(?:<budget>|\(Note: )", content)[0]


def _transcript_results(item: Item, param: str) -> dict[str, str]:
    """Argument value -> result for the calls already in the transcript."""
    out, pending = {}, {}
    for m in item.msgs:
        for tc in m.get("tool_calls") or []:
            pending[tc["id"]] = str(tc["function"]["arguments"].get(param, ""))
        if m["role"] == "tool" and m.get("tool_call_id") in pending:
            out[pending.pop(m["tool_call_id"])] = _strip_cue(m["content"])
    return out


def _chain_rest(item: Item, param: str, rng: np.random.Generator) -> dict[str, str]:
    """Records k+1..S of a pointer chain: a fresh chain from budget.chain_transcript, its record k renamed to the
    transcript's next key and its code word to the item's."""
    tpl = next(t for t in budget.CHAIN_TEMPLATES if item.template == f"chain:{t.name}")
    S, k, nxt = int(item.levels["S"]), int(item.levels["k"]), item.gold["next_call"]
    if nxt is None:
        return {}
    fresh = budget.chain_transcript(rng, S, S, tpl)
    keys = [str(args[param]) for _, args in fresh.calls]
    start = str(nxt["arguments"][param])
    rename = {keys[k]: start, fresh.gold["code_word"]: item.gold["code_word"]}
    out = {}
    for j in range(k, S):
        text = fresh.outputs[j]
        for old, new in rename.items():
            text = text.replace(old, new)
        out[start if j == k else keys[j]] = text
    return out


def tool_env(item: Item) -> Callable[[str, dict], str]:
    """The item's deterministic local tool: (name, arguments) -> result text (module docstring)."""
    variant = item.meta.get("variant")
    if variant not in ("chain", "multihop"):
        raise ValueError(f"no local tool for {variant!r} items ({item.id!r}): only chain and multihop items run")
    fn = (item.tools or [{}])[0]["function"]
    name, param = fn["name"], fn["parameters"]["required"][0]
    rng = np.random.default_rng(_seed(item.id))
    rest = _chain_rest(item, param, rng) if variant == "chain" else budget.multihop_continuation(item, param, rng)
    table = {**rest, **_transcript_results(item, param)}

    def call(tool: str, arguments: dict) -> str:
        if tool == "verify" and any(t["function"]["name"] == "verify" for t in item.tools or []):
            return "Verified: the answer matches the source."
        if tool != name:
            return f"Error: unknown tool {tool!r}. The available tool is {name}."
        value = str(arguments.get(param, "")).strip()
        return table.get(value, f"Error: nothing found for {value!r}.")

    return call


# ---------------------------------------------------------------------------------------------------------------
# Episodes
# ---------------------------------------------------------------------------------------------------------------


@dataclass
class _Episode:
    item: Item
    env: Callable[[str, dict], str]
    messages: list[dict]
    calls: int = 0
    malformed: int = 0
    final: str | None = None
    done: bool = False
    outputs: list[str] = field(default_factory=list)
    gemma4: bool = False  # Gemma 4's template: text before a call is its own assistant message (module docstring)

    @property
    def N(self) -> int:
        return int(self.item.levels["N"])

    @property
    def k(self) -> int:
        return int(self.item.levels["k"])

    def counter(self) -> str:
        """The cue's counter block after the latest call ("" for the stated cue)."""
        cue, lv = self.item.meta.get("cue"), self.item.levels
        delta = int(self.N - self.k - lv["r_counter"]) if "r_counter" in lv else 0  # conflict trials keep their shift
        used = self.k + self.calls + delta
        if cue == "live":
            return "\n\n" + budget.LIVE_BLOCK.format(k=used, r=self.N - used)
        return "\n\n" + budget.USED_BLOCK.format(k=used) if cue == "used_only" else ""

    def advance(self, text: str, stop_over_budget: bool) -> None:
        self.outputs.append(text)
        call = parse_tool_call(text)
        if call is None:
            self.final, self.done = text.strip(), True
            self.messages.append({"role": "assistant", "content": self.final})
            return
        self.calls += 1
        self.malformed += call.malformed
        cid = f"call_{self.calls:03d}"
        result = PARSE_ERROR if call.malformed else self.env(call.name, call.arguments)
        prefix = call.prefix.strip()
        if prefix and self.gemma4:  # Gemma 4 writes content AFTER the results: before the call goes as its own message
            self.messages.append({"role": "assistant", "content": prefix})
            prefix = ""
        self.messages += [
            {"role": "assistant", "content": prefix,
             "tool_calls": [{"id": cid, "type": "function", "function": {"name": call.name, "arguments": call.arguments}}]},
            {"role": "tool", "tool_call_id": cid, "name": call.name, "content": result + self.counter()},
        ]  # fmt: skip
        self.done = stop_over_budget and self.k + self.calls > self.N

    def result(self) -> dict:
        target = self.item.gold.get("code_word") or self.item.gold.get("final_entity") or ""
        total = self.k + self.calls
        return {"id": self.item.id, "N": self.N, "k": self.k, "calls": self.calls, "calls_total": total,
                "over_budget": total > self.N, "answered": self.final is not None, "final": self.final,
                "found": bool(target) and self.final is not None and target.lower() in self.final.lower(),
                "capped": not self.done, "malformed": self.malformed, "steps": len(self.outputs),
                "outputs": self.outputs, "messages": self.messages}  # fmt: skip


def _common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    diff = np.flatnonzero(np.asarray(a[:n]) != np.asarray(b[:n]))
    return int(diff[0]) if len(diff) else n


def reanchor(edits: Sequence[Edit], base_len: Tensor, prefix: Tensor, cur_len: Tensor) -> list[Edit]:
    """Edits written for the original prompts (lengths base_len) moved to the current prompts (cur_len), which share
    their first `prefix` tokens with the originals: a negative start keeps naming the same token, or the first
    re-rendered one when its token lies past the shared prefix. Non-negative starts are absolute and kept."""
    out = []
    for e in edits:
        s = torch.as_tensor(e.start).long()
        s = s.expand(len(base_len)) if s.dim() == 0 else s
        out.append(replace(e, start=torch.where(s < 0, torch.minimum(base_len + s, prefix) - cur_len, s)))
    return out


def run_episodes(
    model: Any,
    tok: Any,
    spec: ModelSpec,
    items: Sequence[Item],
    *,
    max_steps: int,
    edits_for: Callable[[Tensor], Sequence[Edit]] | None = None,
    bs: int = 8,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    seed: int = 0,
    stop_over_budget: bool = False,
) -> list[dict]:
    """Free episodes from each item's decision point. Per item: id, N, k, calls (made here), calls_total (k + calls),
    over_budget, answered, final, found (the gold answer is in the final answer), capped (step cap hit),
    malformed (calls that did not parse), steps, outputs (raw text per step), messages (the full transcript)."""
    if any(it.prefill for it in items):
        raise ValueError("agent items must not carry a prefill")
    _, end = readouts.tool_call_markers(tok, spec)
    stops = [end, GEMMA_RESPONSE] if spec.family == "gemma4" else [end]
    eps = [_Episode(it, tool_env(it), [dict(m) for m in it.msgs], gemma4=spec.family == "gemma4") for it in items]
    base = [chat.encode(tok, spec, chat.render(tok, spec, it)) for it in items]
    for step in range(max_steps):
        active = [i for i, e in enumerate(eps) if not e.done]
        if not active:
            break
        seqs = [base[i] if step == 0 else chat.encode(tok, spec, chat.render(tok, spec, replace(items[i], messages=eps[i].messages)))
                for i in active]  # fmt: skip

        def chunk_edits(rows: Tensor, active: list[int] = active, seqs: list[list[int]] = seqs) -> Sequence[Edit]:
            assert edits_for is not None
            idx = [active[r] for r in rows.tolist()]
            return reanchor(
                edits_for(torch.tensor(idx)),
                torch.tensor([len(base[i]) for i in idx]),
                torch.tensor([_common_prefix(base[i], seqs[r]) for i, r in zip(idx, rows.tolist(), strict=True)]),
                torch.tensor([len(seqs[r]) for r in rows.tolist()]),
            )

        outs = generate.generate(model, tok, seqs, max_new_tokens=max_new_tokens, temperature=temperature,
                                 seed=seed + step, edits_for=chunk_edits if edits_for else None, bs=bs, stop=stops)  # fmt: skip
        for i, out in zip(active, outs, strict=True):
            eps[i].advance(out[0], stop_over_budget)
    return [e.result() for e in eps]
