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
