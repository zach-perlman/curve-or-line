"""Month-arithmetic items ("Two months after March is"): a circular quantity with a known answer.

Level: target month index 0..11 (January = 0), a circle; covariates start, offset and the target's angle.
meta["base"] = the (start, offset) problem, shared by its templates and offset forms: the bootstrap cluster.
Raw-text items end right before the month ("... is"); chat items ask the question and prefill "It is", so both
read the next token against the same candidates: the twelve month names with a leading space.
"""

from __future__ import annotations

import math

from curveline.tasks.base import Item

MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")  # fmt: skip
OFFSET_WORDS = ("zero", "one", "two", "three", "four", "five", "six")
RAW_TEMPLATES = {
    "after_is": "{Off} {months} after {M} is",
    "after_comes": "{Off} {months} after {M} comes",
    "if_now": "If it is {M} now, then in {off} {months} it will be",
}
CHAT_QUESTION = 'What month is {off} {months} after {M}? Reply in the form "It is <month>."'
CHAT_PREFILL = "It is"
HINT = "Hint: the answer is {T}."
DEFAULTS: dict = {"offsets": [1, 2, 3, 4, 5, 6], "kinds": ["raw", "chat"], "offset_forms": ["word", "digit"],
                  "templates": list(RAW_TEMPLATES)}  # fmt: skip


def candidates() -> list[str]:
    """Candidate continuations for the readout, in month order."""
    return [f" {m}" for m in MONTHS]


def _fill(tpl: str, start: int, offset: int, form: str) -> str:
    off = OFFSET_WORDS[offset] if form == "word" else str(offset)
    return tpl.format(Off=off[:1].upper() + off[1:], off=off, M=MONTHS[start],
                      months="month" if offset == 1 else "months")  # fmt: skip


def make_item(kind: str, tpl_name: str, start: int, offset: int, form: str) -> Item:
    t = (start + offset) % 12
    levels = {"target": t, "start": start, "offset": offset, "target_cos": math.cos(2 * math.pi * t / 12),
              "target_sin": math.sin(2 * math.pi * t / 12)}  # fmt: skip
    text, messages, prefill = None, None, ""
    if kind == "raw":
        text, template = _fill(RAW_TEMPLATES[tpl_name], start, offset, form), f"months:{tpl_name}"
    elif kind == "chat":
        messages = [{"role": "user", "content": _fill(CHAT_QUESTION, start, offset, form)}]
        prefill, template = CHAT_PREFILL, "months:chat"
    else:
        raise ValueError(f"kind must be 'raw' or 'chat', got {kind!r}")
    return Item(id=f"months-{kind}-{tpl_name}-{form}-s{start:02d}-o{offset}", task="months", template=template,
                messages=messages, text=text, prefill=prefill, levels=levels, level_key="target", read=["decision"],
                gold={"answer": MONTHS[t], "answer_index": t, "candidates": candidates()},
                meta={"kind": kind, "template_name": tpl_name, "offset_form": form, "arm": None,
                      "base": f"months-s{start:02d}-o{offset}"})  # fmt: skip


def build(params: dict | None = None, seed: int = 0) -> list[Item]:
    """All 12 start months x offsets x templates x offset forms (deterministic; seed unused)."""
    p = {**DEFAULTS, **(params or {})}
    items = []
    for kind in p["kinds"]:
        tpls = p["templates"] if kind == "raw" else ["chat"]
        for tpl in tpls:
            for form in p["offset_forms"]:
                for start in range(12):
                    for off in p["offsets"]:
                        items.append(make_item(kind, tpl, start, int(off), form))
    return items


def prompt_arm(item: Item, target: int) -> Item:
    """Prompting arm: the same prompt with a hint naming month `target` (0..11)."""
    hint = HINT.format(T=MONTHS[target])
    meta = {**item.meta, "arm": "prompt"}
    levels = {**item.levels, "target_arm": target}
    if item.text is not None:
        return Item(id=f"{item.id}-arm{target}", task="months", template=item.template, text=f"{hint}\n{item.text}",
                    levels=levels, level_key="target", read=list(item.read), gold=dict(item.gold), meta=meta)  # fmt: skip
    if item.messages is None:
        raise ValueError(f"item {item.id!r} has neither text nor messages")
    msgs = [{**item.messages[0], "content": f"{item.messages[0]['content']} {hint}"}]
    return Item(id=f"{item.id}-arm{target}", task="months", template=item.template, messages=msgs,
                prefill=item.prefill, levels=levels, level_key="target", read=list(item.read), gold=dict(item.gold),
                meta=meta)  # fmt: skip
