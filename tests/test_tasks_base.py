from __future__ import annotations

import json

import pytest

from curveline.tasks.base import (
    Item,
    anchor_offsets,
    bin_counts,
    bin_index,
    heldout_ids,
    prefill_offsets,
    read_items,
    rotate_levels,
    split_levels,
    split_levels_extrap,
    subsample,
    write_items,
)


def chat_item(**kw) -> Item:
    base = dict(id="a", task="budget", template="t", messages=[{"role": "user", "content": "hi"}],
                levels={"r": 3, "N": 5}, level_key="r", read=["decision"])  # fmt: skip
    return Item(**{**base, **kw})


def test_item_requires_exactly_one_of_messages_or_text():
    with pytest.raises(ValueError, match="exactly one"):
        Item(id="x", task="abc", template="t", messages=None, text=None)
    with pytest.raises(ValueError, match="exactly one"):
        Item(id="x", task="abc", template="t", messages=[], text="a")
    assert Item(id="x", task="abc", template="t", text="X:1").text == "X:1"


def test_item_checks_task_and_level_key_and_casts_levels():
    with pytest.raises(ValueError, match="unknown task"):
        chat_item(task="nope")
    with pytest.raises(ValueError, match="level_key"):
        chat_item(level_key="missing")
    it = chat_item()
    assert it.levels == {"r": 3.0, "N": 5.0} and all(isinstance(v, float) for v in it.levels.values())
    assert it.q == 3.0
    multi = Item(
        id="m", task="abc", template="t", text="X", level_key="dur_left", gold={"pos_levels": {"dur_left": [1]}}
    )
    assert multi.level_key == "dur_left"


def test_jsonl_round_trip_is_exact(tmp_path):
    items = [chat_item(id=f"i{i}", tools=[{"type": "function"}], markers={"digit": 4}, gold={"S": i},
                       meta={"cue": "live", "anchors": {"digit": {"msg": 0, "start": 1, "end": 2}}}) for i in range(3)]  # fmt: skip
    items.append(Item(id="raw", task="abc", template="t", text="X:1\nM:4/4\n", levels={"bar_len": 48},
                      level_key="bar_len", read=["p0"], markers={"p0": 2}))  # fmt: skip
    path = write_items(tmp_path / "sub" / "items.jsonl", items)
    back = read_items(path)
    assert back == items
    assert len(path.read_text().splitlines()) == 4
    assert json.loads(path.read_text().splitlines()[0])["levels"]["r"] == 3.0


def test_write_refuses_duplicate_ids(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        write_items(tmp_path / "x.jsonl", [chat_item(), chat_item()])


def test_split_levels_holds_out_every_third_interior_level():
    train, held = split_levels(range(13))
    assert held == {1.0, 4.0, 7.0, 10.0}
    assert train | held == set(map(float, range(13))) and not train & held
    assert {0.0, 12.0} <= train  # endpoints always train, so held-out levels are interpolation targets
    _, held2 = split_levels([5, 3, 3, 9, 7], every=2, offset=1)  # unsorted, duplicated input
    assert held2 == {5.0}  # sorted unique 3 5 7 9; interior indices 1, 2 -> every 2nd from index 1
    assert split_levels([1, 2]) == ({1.0, 2.0}, set())
    with pytest.raises(ValueError):
        split_levels(range(5), every=1)


def test_split_levels_extrap_reports_the_end_level_separately():
    train, held, ext = split_levels_extrap(range(13))
    assert ext == 12.0 and ext not in train and ext not in held
    assert held == {1.0, 4.0, 7.0, 10.0}
    _, _, ext_min = split_levels_extrap(range(13), side="min")
    assert ext_min == 0.0


@pytest.mark.parametrize("n", range(4, 16))
@pytest.mark.parametrize("side", ["max", "min"])
def test_split_levels_extrap_holds_out_only_interior_levels(n, side):
    """Holding out first and removing the end level after would leave a held-out level (7 of 0..8) outside the
    training range [0, 6], an extrapolation pooled with the interpolation targets."""
    train, held, ext = split_levels_extrap(range(n), side=side)
    assert all(min(train) < x < max(train) for x in held)
    assert ext not in train | held and train | held | {ext} == set(map(float, range(n)))


def test_split_levels_extrap_on_the_budget_levels():
    assert split_levels_extrap(range(9)) == ({0.0, 2.0, 3.0, 5.0, 6.0, 7.0}, {1.0, 4.0}, 8.0)


def test_rotate_levels_gives_the_budget_rotations():
    """Rotation A is the split itself; rotation B holds out 3 and 6 of the same dial levels (1..7: the extrapolation
    level 8 and the descriptive r = 0 never take part); a level outside them, an empty rotation or a held-out end
    level raise."""
    train, held = [1, 3, 4, 6, 7], [2, 5]
    assert rotate_levels(train, held, None) == ([1.0, 3.0, 4.0, 6.0, 7.0], [2.0, 5.0])
    assert rotate_levels(train, held, [6, 3]) == ([1.0, 2.0, 4.0, 5.0, 7.0], [3.0, 6.0])
    for bad in ([8], [0], [3, 8], []):
        with pytest.raises(ValueError, match="dial levels"):
            rotate_levels(train, held, bad)
    with pytest.raises(ValueError, match="strictly inside"):
        rotate_levels(train, held, [1, 4])


def test_heldout_ids():
    items = [chat_item(id=f"i{r}", levels={"r": r, "N": 9}) for r in range(6)]
    assert heldout_ids(items, {1, 4}) == {"i1", "i4"}
    assert heldout_ids(items, {9}, key="N") == {f"i{r}" for r in range(6)}


def test_anchor_offsets_verbatim_window_and_line_fallbacks():
    content = "You have a budget of 12 tool calls for this task."
    s = content.index("12")
    it = chat_item(messages=[{"role": "system", "content": content}, {"role": "user", "content": "go"}],
                   meta={"anchors": {"digit": {"msg": 0, "start": s, "end": s + 2}}})  # fmt: skip
    rendered = f"<sys>\n{content}\n<user>\ngo\n"
    off = anchor_offsets(it, rendered)["digit"]
    assert rendered[off] == "2" and rendered[off - 1] == "1"
    # a template that changes the content around the anchor: the +-40 window still finds it
    tool = "Record abc\nsome padding text that is long enough to push the window\n\n<budget>Tool calls used: 3</budget>"
    s2 = tool.rindex("3")
    it2 = chat_item(messages=[{"role": "tool", "content": tool}], meta={"anchors": {"counter": {"msg": 0, "start": s2,
                                                                                               "end": s2 + 1}}})  # fmt: skip
    escaped = json.dumps(tool)  # newlines become \n escapes: only the anchor's own line survives verbatim
    off2 = anchor_offsets(it2, f"<tool>{escaped}</tool>")["counter"]
    assert f"<tool>{escaped}</tool>"[off2] == "3"
    with pytest.raises(ValueError, match="not found"):
        anchor_offsets(it, "nothing here")
    raw = Item(id="r", task="abc", template="t", text="abc", meta={"anchors": {"x": {"msg": 0, "start": 1, "end": 3}}})
    assert anchor_offsets(raw, "abc") == {"x": 2}


def test_prefill_offsets():
    rendered = "<prompt>- Mercury\n- Venus"
    assert prefill_offsets(rendered, "- Mercury\n- Venus", [2, 9]) == [10, 17]
    with pytest.raises(ValueError):
        prefill_offsets(rendered, "nope", [0])


def test_subsample_is_seeded_and_capped():
    items = [chat_item(id=f"i{i}", levels={"r": i % 3, "N": 5}) for i in range(30)]
    a = subsample(items, 4, ["r"], seed=1)
    assert len(a) == 12 and a == subsample(items, 4, ["r"], seed=1)
    assert a != subsample(items, 4, ["r"], seed=2)


def test_bin_counts_close_the_last_bin_and_skip_none():
    edges = [0.0, 0.5, 1.0]
    assert [bin_index(v, edges) for v in (0.0, 0.49, 0.5, 1.0, 1.2, None)] == [0, 0, 1, 1, None, None]
    assert bin_counts([0.1, 0.6, 1.0, None, -0.1], edges) == [1, 2]
