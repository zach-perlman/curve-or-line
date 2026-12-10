"""Twin items (review 6: metric): the same transcript with its budget or list length rewritten to a target level is
exactly what the task's own builder renders at that level; items without a twin say so (None)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from curveline.tasks import budget, lists, twins


def _transcript(seed: int = 0, S: int = 14, k: int = 3) -> budget.Transcript:
    rng = np.random.default_rng(seed)
    tr = budget.chain_transcript(rng, S, k, budget.CHAIN_TEMPLATES[0])
    tr.filler = "Some background notes."
    return tr


@pytest.mark.parametrize("cue", ["stated", "live", "used_only"])
@pytest.mark.parametrize("readout", ["decision", "forced", "stated_left", "check"])
@pytest.mark.parametrize("form", ["digit", "word"])
def test_budget_twin_is_the_same_transcript_at_the_target(cue, readout, form):
    tr = _transcript()
    item = budget.make_item(tr, 9, cue, item_id="x", meta={"base": "b"}, readout=readout, form=form, seed=5)
    want = budget.make_item(tr, 7, cue, item_id="y", meta={"base": "b"}, readout=readout, form=form, seed=5)
    got = twins.twin(item, 4.0)  # k = 3: r* = 4 -> N' = 7
    assert got is not None
    assert got.messages == want.messages
    assert got.levels["r"] == 4 and got.levels["N"] == 7 and got.levels["k"] == 3
    assert got.levels["len_approx"] == want.levels["len_approx"]
    assert got.meta["anchors"] == want.meta["anchors"]
    assert got.meta["eval_only"] and got.meta["twin_of"] == "x" and got.id == "x-twin4"
    assert got.tools == want.tools and got.read == want.read


def test_budget_twin_two_digit_budget_moves_the_counter_anchor():
    tr = _transcript(S=20, k=2)
    item = budget.make_item(tr, 9, "live", item_id="x", meta={}, seed=1)
    want = budget.make_item(tr, 12, "live", item_id="y", meta={}, seed=1)
    got = twins.budget_twin(item, 10)
    assert got is not None and got.messages == want.messages and got.meta["anchors"] == want.meta["anchors"]


def test_no_budget_twin_where_none_exists():
    tr = _transcript()
    cases: list[tuple[str, dict[str, Any]]] = [("none", {}), ("stated", {"form": "set"}), ("live", {"delta": 1}),
                                               ("stated", {"arm_target": 2})]  # fmt: skip
    for cue, kw in cases:
        N = 7 if kw.get("form") == "set" else 9
        item = budget.make_item(tr, N, cue, item_id="x", meta={}, seed=0, **kw)
        assert twins.twin(item, 4.0) is None, (cue, kw)
    item = budget.make_item(tr, 9, "stated", item_id="x", meta={}, seed=0)
    assert twins.twin(item, 4.5) is None and twins.twin(item, -1) is None
    with pytest.raises(ValueError, match="budget anchor"):
        twins.budget_twin(item.__class__(**{**item.__dict__, "levels": {**item.levels, "N": 8}}), 4)


def test_lists_twin_asks_for_e_plus_left_items():
    order = list(lists.POOLS["sports"][:9])
    kw: dict[str, Any] = {"template": "pool:sports", "fmt": "commas", "e_min": 1, "readouts": ["decision", "stated_left"],
          "gold": {"members": order, "aliases": {}}, "meta": {"kind": "instructed", "base": "b"}}  # fmt: skip
    big = lists._cut_items(
        base_id="L9", user=lists.user_prompt("List 9 sports", "any", "commas"), order_list=order, **kw
    )
    small = lists._cut_items(base_id="L6", user=lists.user_prompt("List 6 sports", "any", "commas"),
                             order_list=order[:6], **kw)  # fmt: skip
    for ro in ("decision", "stated_left"):
        item = next(it for it in big if it.levels["e"] == 4 and it.meta["readout"] == ro)
        want = next(it for it in small if it.levels["e"] == 4 and it.meta["readout"] == ro)
        got = twins.twin(item, 2.0)
        assert got is not None
        assert got.messages == want.messages and got.prefill == want.prefill
        assert got.levels["items_left"] == 2 and got.levels["K"] == 6 and got.gold["K"] == 6
    exh = lists.build({"sets": ["planets"], "kinds": ["exhaustion"], "orders": ["any"], "n_any": 1}, 0)
    assert all(twins.twin(it, 2.0) is None for it in exh)


def _changed(a: list[dict], b: list[dict]) -> list[str]:
    """The message contents that differ between two renderings, as (before, after) character runs."""
    out = []
    for x, y in zip(a, b, strict=True):
        if x != y:
            i = next(j for j, (p, q) in enumerate(zip(x["content"], y["content"], strict=False)) if p != q)
            out.append(x["content"][i : i + 3] + " -> " + y["content"][i : i + 3])
    return out


def test_harvest_twins_put_every_budget_base_at_every_level_with_only_the_budget_rewritten():
    """Review 7 (twins for fitting): a base built at r = 8 is rendered at every level; only the budget sentence's number
    differs between its renderings, calls made k is constant, ids end -twin<r>, the rows are fitted (not eval-only);
    an item without a twin (no-budget cue) stays as it is."""
    items = budget.build({"N_main": [9, 10], "r_range": [8, 8], "per_cell": 2, "per_cell_task": 0,
                          "multihop_per_cell": 1, "multihop_per_cell_task": 0, "N_long": [], "cues": ["stated", "none"], "readouts": ["decision"],
                          "paraphrase_reps": 0, "form_reps": 0, "conflict_frac": 0.0, "pad": False}, seed=0)  # fmt: skip
    out = twins.harvest_twins(items, [float(r) for r in range(9)])
    stated = [it for it in items if it.meta["cue"] == "stated"]
    assert len(out) == 9 * len(stated) + len(items) - len(stated)
    kept = [it for it in out if not it.meta.get("twinned")]
    assert {it.meta["cue"] for it in kept} == {"none"} and all(it in items for it in kept)
    by_base: dict[str, list] = {}
    for it in out:
        if it.meta.get("twinned"):
            by_base.setdefault(it.meta["base"], []).append(it)
    assert len(by_base) == len(stated) == 6  # 2 chains + 1 multi-hop trail per k = 1, 2
    for its in by_base.values():
        assert sorted(it.levels["r"] for it in its) == list(map(float, range(9)))
        assert len({it.levels["k"] for it in its}) == 1 and all(not it.meta["eval_only"] for it in its)
        assert all(it.levels["N"] == it.levels["k"] + it.levels["r"] for it in its)
        ref = its[-1]  # r = 8: the base as built
        assert ref.messages == next(i for i in stated if i.id == ref.meta["twin_of"]).messages
        for it in its[:-1]:
            diff = _changed(ref.messages, it.messages)
            assert len(diff) == 1 and it.id == f"{ref.meta['twin_of']}-twin{int(it.levels['r'])}", diff


def test_harvest_twins_render_an_instructed_list_prefix_at_every_level_and_keep_exhaustion_lists():
    """Review 7: instructed lists cut once (instructed_cut) and asked for K' = e + left at every level; the prefix and
    e are the same everywhere; exhaustion lists (no twin) keep their own cuts, un-twinned."""
    items = lists.build({"sets": ["days"], "kinds": ["exhaustion", "instructed"], "orders": ["any"], "n_any": 1,
                         "instructed_pools": ["fruits"], "instructed_K": [7, 8], "formats": ["bullets"],
                         "readouts": ["decision"], "max_left": 6, "instructed_cut": 6}, seed=0)  # fmt: skip
    ins = [it for it in items if it.meta["kind"] == "instructed"]
    assert len(ins) == 4 and {it.levels["items_left"] for it in ins} == {6.0}  # one cut per list (2 K x 2 orders)
    out = twins.harvest_twins(items, [float(x) for x in range(7)])
    tw = [it for it in out if it.meta.get("twinned")]
    assert len(tw) == 7 * len(ins) and len(out) - len(tw) == len(items) - len(ins) == 7  # days: cut at 0..6
    for base in {it.meta["base"] for it in tw}:
        its = [it for it in tw if it.meta["base"] == base]
        assert sorted(it.levels["items_left"] for it in its) == list(map(float, range(7)))
        assert len({it.prefill for it in its}) == 1 and len({it.levels["e"] for it in its}) == 1
        assert {it.messages[0]["content"].split()[1] for it in its} == {str(int(it.levels["e"]) + x) for x in range(7)
                                                                       for it in its[:1]}  # fmt: skip
