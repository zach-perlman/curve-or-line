"""Month-arithmetic items ("Two months after March is", "Two months before March is"): a circular quantity with a
known answer.

Level: target month index 0..11 (January = 0), a circle; covariates start, the signed offset (negative: "before") and
the target's angle. A problem is (start, signed offset): offsets 1..11 after and before, so each target month has 22
problems. meta["base"] = the problem, shared by its templates and offset forms: the bootstrap cluster and the unit of
the dev / test split, the cross-fit folds and the split-half noise rule (geometry.offline_rank needs >= 2 units per
level in each fold's fit; with 22 per month the pick's 30% dev split keeps 7 per month).
Raw-text items end right before the month ("... is"); chat items ask the question and prefill "It is", so both
read the next token against the same candidates: the twelve month names with a leading space.

Copy items (kind "copy", 2026-12-14; never in the default kinds) name a month once and ask it straight back ("The
conference is in March. So the conference is in the month of"): the answer is the named month, offset 0. Their
"month" anchor (meta["anchors"]) is the month name's own token, where Engels et al. (2024, "Not all language model
features are linear") found the months circle, so a read there edits the month the model will copy and the readout
at the end scores it against the identity target. A problem is (month, subject), 22 subjects per month, the same
unit as the arithmetic grid's. Qwen3.8-27B's arithmetic items hold the answer month at the final token only in its
last layers (an exploratory probe of 2026-12-14: leave-one-start-out R^2 of (cos, sin) ~ 0 at layers 8-52, 0.10-0.21
at 56-64), so the arithmetic control read there in layers 20-44 found no structure.
"""

from __future__ import annotations

import math

from curveline.tasks.base import Item

MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")  # fmt: skip
OFFSET_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven")
RAW_TEMPLATES = {
    "after_is": "{Off} {months} after {M} is",
    "after_comes": "{Off} {months} after {M} comes",
    "if_now": "If it is {M} now, then in {off} {months} it will be",
    "before_is": "{Off} {months} before {M} is",
    "before_comes": "{Off} {months} before {M} comes",
    "if_ago": "If it is {M} now, then {off} {months} ago it was",
}
CHAT_QUESTIONS = {
    "chat": 'What month is {off} {months} after {M}? Reply in the form "It is <month>."',
    "chat_before": 'What month is {off} {months} before {M}? Reply in the form "It is <month>."',
}
DIRECTION = {"after_is": 1, "after_comes": 1, "if_now": 1, "chat": 1,
             "before_is": -1, "before_comes": -1, "if_ago": -1, "chat_before": -1}  # fmt: skip
DIRECTIONS = {"after": 1, "before": -1}
COPY_TEMPLATES = {
    "copy_so": "{S} is in {M}. So {s} is in the month of",
    "copy_month": "{S} takes place in {M}. The month of {s} is",
    "copy_answer": "When is {s}? {S} is in {M}. Answer: {s} is in",
}
SUBJECTS = ("the conference", "the wedding", "the festival", "the audit", "the product launch", "the board meeting",
            "the marathon", "the exam", "the trip", "the concert", "the deadline", "the move", "the reunion",
            "the review", "the workshop", "the fundraiser", "the tournament", "the release", "the inspection",
            "the retreat", "the hearing", "the election")  # fmt: skip
COPY_ANCHOR = "month"  # the copy items' anchor read: the month name's token
CHAT_PREFILL = "It is"
HINT = "Hint: the answer is {T}."
DEFAULTS: dict = {"offsets": list(range(1, 12)), "directions": ["after", "before"], "kinds": ["raw", "chat"],
                  "offset_forms": ["word", "digit"], "templates": list(RAW_TEMPLATES),
                  "copy_templates": list(COPY_TEMPLATES), "subjects": len(SUBJECTS)}  # fmt: skip


def candidates() -> list[str]:
    """Candidate continuations for the readout, in month order."""
    return [f" {m}" for m in MONTHS]


def _fill(tpl: str, start: int, offset: int, form: str) -> str:
    off = OFFSET_WORDS[offset] if form == "word" else str(offset)
    return tpl.format(Off=off[:1].upper() + off[1:], off=off, M=MONTHS[start],
                      months="month" if offset == 1 else "months")  # fmt: skip


def make_item(kind: str, tpl_name: str, start: int, offset: int, form: str) -> Item:
    """One rendering of the problem (start, offset months after or before it, by the template's DIRECTION)."""
    sign = DIRECTION[tpl_name]
    signed = sign * offset
    t = (start + signed) % 12
    levels = {"target": t, "start": start, "offset": signed, "target_cos": math.cos(2 * math.pi * t / 12),
              "target_sin": math.sin(2 * math.pi * t / 12)}  # fmt: skip
    text, messages, prefill = None, None, ""
    if kind == "raw" and tpl_name in RAW_TEMPLATES:
        text, template = _fill(RAW_TEMPLATES[tpl_name], start, offset, form), f"months:{tpl_name}"
    elif kind == "chat" and tpl_name in CHAT_QUESTIONS:
        messages = [{"role": "user", "content": _fill(CHAT_QUESTIONS[tpl_name], start, offset, form)}]
        prefill, template = CHAT_PREFILL, f"months:{tpl_name}"
    else:
        raise ValueError(f"kind must be 'raw' (a RAW_TEMPLATES name) or 'chat' (a CHAT_QUESTIONS name), got "
                         f"{kind!r} with {tpl_name!r}")  # fmt: skip
    return Item(id=f"months-{kind}-{tpl_name}-{form}-s{start:02d}-o{offset}", task="months", template=template,
                messages=messages, text=text, prefill=prefill, levels=levels, level_key="target", read=["decision"],
                gold={"answer": MONTHS[t], "answer_index": t, "candidates": candidates()},
                meta={"kind": kind, "template_name": tpl_name, "offset_form": form, "arm": None,
                      "direction": "after" if sign > 0 else "before", "base": f"months-s{start:02d}-o{signed:+d}"})  # fmt: skip


def make_copy_item(tpl_name: str, month: int, subject: int) -> Item:
    """One rendering of the copy problem (month, subject): the month named once, asked straight back (module
    docstring); anchor "month" = the month name's span."""
    subj = SUBJECTS[subject]
    text = COPY_TEMPLATES[tpl_name].format(S=subj[:1].upper() + subj[1:], s=subj, M=MONTHS[month])
    at = text.index(MONTHS[month])
    levels = {"target": month, "start": month, "offset": 0, "target_cos": math.cos(2 * math.pi * month / 12),
              "target_sin": math.sin(2 * math.pi * month / 12)}  # fmt: skip
    return Item(id=f"months-copy-{tpl_name}-s{month:02d}-x{subject:02d}", task="months", template=f"months:{tpl_name}",
                text=text, levels=levels, level_key="target", read=[COPY_ANCHOR, "decision"],
                gold={"answer": MONTHS[month], "answer_index": month, "candidates": candidates()},
                meta={"kind": "copy", "template_name": tpl_name, "offset_form": "none", "arm": None, "direction": "copy",
                      "subject": subj, "base": f"months-copy-s{month:02d}-x{subject:02d}",
                      "anchors": {COPY_ANCHOR: {"start": at, "end": at + len(MONTHS[month])}}})  # fmt: skip


def build(params: dict | None = None, seed: int = 0) -> list[Item]:
    """All 12 start months x offsets x directions x templates x offset forms (deterministic; seed unused). Each raw
    template and chat question renders the problems of its own direction. Kind "copy": 12 months x `subjects`
    subjects x the copy templates."""
    p = {**DEFAULTS, **(params or {})}
    signs = {DIRECTIONS[d] for d in p["directions"]}
    items = []
    for kind in p["kinds"]:
        if kind == "copy":
            if not 2 <= int(p["subjects"]) <= len(SUBJECTS):
                raise ValueError(f"subjects must be 2..{len(SUBJECTS)}, got {p['subjects']}")
            items += [make_copy_item(t, m, x) for t in p["copy_templates"] for m in range(12)
                      for x in range(int(p["subjects"]))]  # fmt: skip
            continue
        tpls = p["templates"] if kind == "raw" else list(CHAT_QUESTIONS)
        for tpl in tpls:
            if DIRECTION[tpl] not in signs:
                continue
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
        shift = len(hint) + 1  # raw anchors are offsets into the text: the hint line moves them
        meta["anchors"] = {n: {**a, "start": a["start"] + shift, "end": a["end"] + shift}
                           for n, a in item.meta.get("anchors", {}).items()}  # fmt: skip
        return Item(id=f"{item.id}-arm{target}", task="months", template=item.template, text=f"{hint}\n{item.text}",
                    levels=levels, level_key="target", read=list(item.read), gold=dict(item.gold), meta=meta)  # fmt: skip
    if item.messages is None:
        raise ValueError(f"item {item.id!r} has neither text nor messages")
    msgs = [{**item.messages[0], "content": f"{item.messages[0]['content']} {hint}"}]
    return Item(id=f"{item.id}-arm{target}", task="months", template=item.template, messages=msgs,
                prefill=item.prefill, levels=levels, level_key="target", read=list(item.read), gold=dict(item.gold),
                meta=meta)  # fmt: skip
