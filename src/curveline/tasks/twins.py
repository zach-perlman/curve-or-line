"""Twin items for the headline metric (review 6: metric): the SAME transcript with its stated quantity rewritten so
that the graded level equals a target. A row steered toward target t is scored against its own twin's unsteered
readout (the correct answer for that very transcript), not against the mean of other items at t, whose within-level
spread hides a biased line.

- budget: calls left r = N - k after the k calls made; the twin of target r* states N' = k + r* (the system sentence's
  budget, digit or word form; under the live cue every block's "remaining" too), so its r is r*. No twin: the
  no-budget cue (level k, no budget to rewrite), the digit-free set form (a set of N' items may not exist), conflict
  and prompting-arm items.
- lists: items left = K - e after the e items written; the twin of an instructed list ("List K X ...") asks for
  K' = e + left. Exhaustion lists have no twin: their K is the size of a set in the world.
Twins are eval-only (never fitted); ids end "-twin<t>". pipeline.twin_values renders and reads them.

Review 7 (method), twins for fitting: harvest_twins renders every item that has a twin at EVERY harvest level (its own
included, through the same code path), so one base transcript (or list prefix) appears at every level with only the
stated quantity rewritten: budget N' = k + r at fixed calls made k, lists K' = e + left at fixed items so far e.
Those rows are fitted (eval_only False, meta.twinned True, meta.twin_of = the base item's id; meta.base is the base
item's); items without a twin (no-budget cue, set form, exhaustion lists) are kept as they are, un-twinned.
pipeline.task_items(twin_levels=...) applies it after the item filter (exp10 params.twin_levels).

Review 8, two twin families (meta.twin_family): these rewrite twins hold calls made k fixed, so within a base the stated
budget moves with r (N = k + r): family "N" (lists: "K"). The budget's k-cut twins (tasks/budget.py, params
kcut_levels) hold N fixed and cut the same transcript after k = N - r calls: family "k", built by budget.build already
twinned; harvest_twins keeps them as they are. Pooled with base fixed effects, r is then identified apart from N.
"""

from __future__ import annotations

import copy
import re

from curveline.tasks import budget
from curveline.tasks.base import Item

_LIVE = re.compile(r"<budget>Tool calls used: (-?\d+), remaining: (-?\d+)</budget>")


def _twin_meta(item: Item, target: int) -> dict:
    return {**item.meta, "twin_of": item.id, "twin_target": target, "eval_only": True}


def budget_twin(item: Item, r: int) -> Item | None:
    """`item` with its budget rewritten to N' = k + r (module docstring); None where no twin exists. Raises if the
    rendered budget does not read N (an item that was edited after rendering)."""
    meta = item.meta
    if item.task != "budget" or item.messages is None or r < 0:
        return None
    cue, form = meta.get("cue"), meta.get("cue_form", "digit")
    if cue not in budget.CUES or form not in ("digit", "word") or meta.get("conflict") or meta.get("arm"):
        return None
    anchors = copy.deepcopy(meta.get("anchors") or {})
    if "digit" not in anchors:
        return None
    k, N = int(item.levels["k"]), int(item.levels["N"])
    n2 = k + r
    say = {"digit": str, "word": budget.number_word}[form]
    msgs = [dict(m) for m in item.messages]
    a = anchors["digit"]
    text = msgs[a["msg"]]["content"]
    if text[a["start"] : a["end"]] != say(N):
        raise ValueError(f"{item.id!r}: the budget anchor reads {text[a['start'] : a['end']]!r}, not {say(N)!r}")
    msgs[a["msg"]] = {**msgs[a["msg"]], "content": text[: a["start"]] + say(n2) + text[a["end"] :]}
    a["end"] = a["start"] + len(say(n2))
    if cue == "live":
        for j, m in enumerate(msgs):
            if m["role"] == "tool":
                msgs[j] = {**m, "content": _LIVE.sub(lambda g: budget.LIVE_BLOCK.format(k=g[1], r=n2 - int(g[1])),
                                                     m["content"])}  # fmt: skip
        c = anchors.get("counter")
        if c is not None:
            content = msgs[c["msg"]]["content"]
            used = int(_LIVE.findall(content)[-1][0])
            end = len(content) - len("</budget>")
            anchors["counter"] = {**c, "start": end - len(str(n2 - used)), "end": end}
    levels = {**item.levels, "r": float(r), "N": float(n2),
              "len_approx": float(budget.prompt_length(msgs))}  # fmt: skip
    return Item(id=f"{item.id}-twin{r}", task=item.task, template=item.template, messages=msgs, text=item.text,
                prefill=item.prefill, tools=item.tools, levels=levels, level_key=item.level_key, read=list(item.read),
                markers=dict(item.markers), gold=dict(item.gold),
                meta={**_twin_meta(item, r), "anchors": anchors})  # fmt: skip


def lists_twin(item: Item, left: int) -> Item | None:
    """An instructed list's item asking for K' = e + left items (module docstring); None for exhaustion lists and
    prompting-arm items."""
    if item.task != "lists" or item.messages is None or left < 0:
        return None
    if item.meta.get("kind") != "instructed" or item.meta.get("arm"):
        return None
    e, K = int(item.levels["e"]), int(item.levels["K"])
    msgs = [dict(m) for m in item.messages]
    head = f"List {K} "
    if not msgs[0]["content"].startswith(head):
        raise ValueError(f"{item.id!r}: the user turn does not start with {head!r}")
    msgs[0] = {**msgs[0], "content": f"List {e + left} " + msgs[0]["content"][len(head) :]}
    levels = {**item.levels, "items_left": float(left), "K": float(e + left)}
    return Item(id=f"{item.id}-twin{left}", task=item.task, template=item.template, messages=msgs, text=item.text,
                prefill=item.prefill, tools=item.tools, levels=levels, level_key=item.level_key, read=list(item.read),
                markers=dict(item.markers), gold={**item.gold, "K": e + left},
                meta=_twin_meta(item, left))  # fmt: skip


TWINS = {"budget": budget_twin, "lists": lists_twin}  # tasks with twins: the headline metric "twin" (review 6)
REWRITES = {"budget": "N", "lists": "K"}  # review 8: the stated quantity each task's twins rewrite (meta.twin_family)


def twin(item: Item, target: float) -> Item | None:
    """The item's twin at `target` (an integer level), None where the task or item has none."""
    fn = TWINS.get(item.task)
    if fn is None or not float(target).is_integer():
        return None
    return fn(item, int(target))


def harvest_twins(items: list[Item], levels: list[float]) -> list[Item]:
    """Review 7: each item with a twin at every level in `levels` -> its twins there, fitted rows (eval_only False,
    meta.twinned True, twin_of = the item's id; review 8: twin_family REWRITES[task]); an item without a twin at some
    level stays as it is (un-twinned), and an item that is a twin already (the budget's k-cut family) too.
    Order: the items' order, each item's twins in the order of `levels`."""
    out: list[Item] = []
    for it in items:
        tws = [None] if it.meta.get("twinned") else [twin(it, x) for x in levels]
        if any(t is None for t in tws):
            out.append(it)
            continue
        for t in tws:
            assert t is not None
            t.meta = {**t.meta, "eval_only": False, "twinned": True, "twin_family": REWRITES[t.task]}
            out.append(t)
    return out


def family_of(item: Item) -> str | None:
    """Review 8: an item's twin family (meta.twin_family: "N" / "K" for rewrite twins, "k" for the budget's k-cut
    twins), None for an item that is not a fitted twin."""
    return item.meta.get("twin_family") if item.meta.get("twinned") else None


__all__ = ["REWRITES", "TWINS", "budget_twin", "family_of", "harvest_twins", "lists_twin", "twin"]
