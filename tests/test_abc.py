from __future__ import annotations

import numpy as np
import pytest

from curveline.tasks import abc as A

HEAD = "X:1\nT:Fixture\nM:{m}\nL:1/8\nK:G\n"


def body_start(text: str) -> int:
    return text.index("K:G\n") + len("K:G\n")


def test_generated_tunes_are_valid_for_every_meter():
    rng = np.random.default_rng(0)
    for meter in A.METERS:
        for pickup in (False, True):
            for repeats in (False, True):
                t = A.generate_tune(rng, meter, bars=(8,), pickup=pickup, repeats=repeats)
                ps = A.parse(t)
                assert ps.valid and A.validate(t) == []
                kinds = [b["kind"] for b in ps.bars]
                assert kinds.count("pickup") == int(pickup) and kinds.count("full") == 16
                assert {b["strain"] for b in ps.bars} == {0, 1}


def test_parse_hand_written_tune():
    # 6/8 (36 units per bar): pickup "D" (6); bar 1: broken + eighth (9 + 3 + 6) and a triplet group (4+4+4+6);
    # bar 2: chord symbol, grace note, accidental, dotted quarter + quarter-eighth
    text = HEAD.format(m="6/8") + 'D|:G>AB (3cdcB|"D"{g}^F3 G2A:|\n'
    ps = A.parse(text)
    s = body_start(text)
    body = text[s:]
    left = {body[i]: ps.dur_left[s + i] for i in range(len(body)) if ps.note_end[s + i]}
    assert ps.dur_left[s] == 0 and ps.in_pickup[s]  # pickup "D" fills its own (short) bar
    i_g = s + body.index("G>")
    assert ps.dur_left[i_g] == 36 - 9  # G is dotted by ">"
    assert ps.dur_left[s + body.index(">A") + 1] == 36 - 12
    assert ps.dur_left[s + body.index("B (")] == 18
    assert ps.dur_left[s + body.index("dc")] == 18 - 8 and ps.dur_left[s + body.index("B|")] == 0
    assert ps.dur_left[s + body.index("3 ")] == 18 and ps.dur_left[s + body.index("A:")] == 0
    assert ps.dur_left[s + body.index('"D"')] == 36  # chord symbol: zero duration
    assert [b["kind"] for b in ps.bars] == ["pickup", "full", "full"] and ps.valid
    assert ps.bars_left[s] == 2 and ps.bars_left[s + body.index("B|")] == 2
    assert ps.bars_left[s + body.index("B|") + 1] == 1  # after the bar line one bar is left
    assert ps.chars_since_bar[s + body.index("|:") + 2] == 1
    assert left  # note ends found


def test_invalid_bar_flagged_and_header_nan():
    text = HEAD.format(m="4/4") + "|ABcd efga|ABc d2|\n"
    bad = A.validate(text)
    assert len(bad) == 1 and bad[0]["total"] == 30 and bad[0]["index"] == 1
    ps = A.parse(text)
    assert np.isnan(ps.dur_left[0]) and np.isnan(ps.bars_left[3])
    with pytest.raises(ValueError, match="unsupported"):
        A.parse(HEAD.format(m="4/4") + "[CEG]2|")
    with pytest.raises(ValueError, match="meter"):
        A.parse(HEAD.format(m="5/4") + "A|")


def test_perturbations_shift_one_bar_by_one_eighth():
    rng = np.random.default_rng(3)
    for _ in range(20):
        t = A.generate_tune(rng, "4/4", bars=(8,), pickup=bool(rng.random() < 0.5))
        for op, sign in (("insert", 1), ("delete", -1)):
            new, info = A.perturb(t, op, rng)
            bad = A.validate(new)
            assert len(bad) == 1 and bad[0]["total"] - 48 == sign * 6 == info["dur"]
            assert bad[0]["index"] == info["bar"] and bad[0]["strain"] == info["strain"]
            assert len(new) - len(t) in ((1, 2) if op == "insert" else (-1, -2, -3))


def test_items_markers_and_levels():
    items = A.build({"tunes_per_meter": 3, "perturb_frac": 0.5}, seed=0)
    assert items == A.build({"tunes_per_meter": 3, "perturb_frac": 0.5}, seed=0)
    assert {i.meta["meter"] for i in items} == set(A.METERS)
    for it in items:
        assert it.task == "abc" and it.text and it.messages is None and it.level_key == "dur_left"
        ps = A.parse(it.text)
        assert list(it.markers) == it.read
        for name, d in zip(it.read, it.gold["pos_levels"]["dur_left"], strict=True):
            c = it.markers[name]
            assert ps.note_end[c] and ps.dur_left[c] == d
        assert it.gold["valid"] == (it.meta["perturb"] is None)
    dl = np.concatenate([i.gold["pos_levels"]["dur_left"] for i in items])
    cs = np.concatenate([i.gold["pos_levels"]["chars_since_bar"] for i in items])
    assert abs(np.corrcoef(dl, cs)[0, 1]) < 0.8  # character count is not a proxy for duration
    gate = A.gate_items({"tunes_per_meter": 2})
    assert len(gate) == 12 and all(g.meta["perturb"] is None for g in gate)


def test_token_covariates():
    text = "AB|cd e|f"
    offsets = [(0, 0), (0, 2), (2, 3), (3, 5), (5, 6), (6, 7), (7, 8), (8, 9)]
    assert A.tokens_since_bar(offsets, text).tolist() == [-1, -1, 0, 1, 2, 3, 0, 1]
    assert A.aligned(offsets, [1, 0, 4]).tolist() == [True, False, True]
