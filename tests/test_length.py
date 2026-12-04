from __future__ import annotations

import numpy as np
import pytest

from curveline.tasks import length as LN


def test_topics_and_grid():
    assert len(LN.TOPICS) == 120 and len(set(LN.TOPICS)) == 120
    items = LN.build()
    assert len(items) == 120 * 14 and len({i.id for i in items}) == len(items)
    it = items[0]
    assert it.msgs[0]["content"] == f"{LN.TOPICS[0]}\n\n[Requirement] Your answer must be exactly 5 words long."
    assert it.level_key == "N" and it.levels["N"] == 5 and it.template == "topic:000"
    assert {i.levels["N"] for i in items} == set(map(float, LN.NS))
    gate = LN.gate_items(seed=0)
    assert (
        len(gate) == 20 * 7
        and gate == LN.gate_items(seed=0)
        and {g.levels["N"] for g in gate} == {5, 10, 20, 50, 100, 200, 500}
    )


def test_word_counting_and_prose_filter():
    assert LN.count_words("  one two\nthree  ") == 3
    assert LN.length_deviation("a b c d", 5) == pytest.approx(0.2)
    assert LN.is_plain_prose("Just a sentence. And another one.")
    for bad in ("# Title\ntext", "- item\n- item", "1. first", "Some **bold** text", "```code```", ""):
        assert not LN.is_plain_prose(bad), bad


def offsets_for(pieces: list[str], start: int = 0) -> list[tuple[int, int]]:
    """A hand-made offset mapping: consecutive pieces of text, plus a special token with (0, 0) first."""
    out, pos = [(0, 0)], start
    for p in pieces:
        out.append((pos, pos + len(p)))
        pos += len(p)
    return out


def test_word_initial_tokens_and_remaining_levels():
    prompt = "<prompt>"
    text = "Rain fell softly overnight."
    pieces = ["Rain", " fell", " soft", "ly", " over", "night", "."]
    offs = offsets_for([prompt, *pieces])
    toks, t = LN.word_initial_tokens(offs, text, start=len(prompt))
    assert toks.tolist() == [2, 3, 4, 6] and t.tolist() == [1, 2, 3, 4]
    lv = LN.remaining_levels(offs, text, N=6, start=len(prompt))
    assert lv["realised"].tolist() == [3, 2, 1, 0] and lv["instructed"].tolist() == [5, 4, 3, 2]
    assert set(lv["W"].tolist()) == {4} and set(lv["N"].tolist()) == {6}
    # a token that covers two word starts keeps the later word
    toks2, t2 = LN.word_initial_tokens(offsets_for(["a b", " c"]), "a b c")
    assert toks2.tolist() == [1, 2] and t2.tolist() == [2, 3]
    with pytest.raises(ValueError):
        LN.word_initial_tokens(offsets_for(["ab"]), "ab cd")


def test_with_response():
    item = LN.build({"topics": [3], "Ns": [8]})[0]
    resp = "The bees work hard all summer long."
    tf = LN.with_response(item, resp)
    assert tf.prefill == resp and tf.levels["W"] == 7 and tf.level_key == "realised"
    pos = tf.gold["prefill_positions"]
    assert [resp[p] for p in pos] == ["T", "b", "w", "h", "a", "s", "l"]
    assert tf.gold["pos_levels"]["realised"] == list(range(6, -1, -1))
    assert tf.gold["pos_levels"]["instructed"][0] == 7 and tf.meta["plain"]
    assert np.isclose(tf.meta["deviation"], 1 / 8)
