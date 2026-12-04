from __future__ import annotations

from collections import Counter

from curveline.tasks import months as M


def test_grid_answers_and_candidates():
    items = M.build()
    assert len(items) == (3 + 1) * 2 * 12 * 6 and len({i.id for i in items}) == len(items)
    it = next(i for i in items if i.id == "months-raw-after_is-word-s02-o2")
    assert it.text == "Two months after March is" and it.gold["answer"] == "May" and it.levels["target"] == 4
    one = next(i for i in items if i.id == "months-raw-after_is-digit-s11-o1")
    assert one.text == "1 month after December is" and one.gold["answer"] == "January" and one.levels["target"] == 0
    chat = next(i for i in items if i.meta["kind"] == "chat")
    assert chat.prefill == "It is" and chat.msgs[0]["content"].startswith("What month is")
    assert M.candidates()[4] == " May" and len(M.candidates()) == 12
    for i in items:
        assert i.gold["candidates"][int(i.levels["target"])] == " " + i.gold["answer"]
    # every target month appears equally often: the circle is sampled evenly
    assert len(set(Counter(int(i.levels["target"]) for i in items).values())) == 1


def test_prompt_arm():
    items = M.build({"kinds": ["raw", "chat"], "templates": ["after_is"], "offset_forms": ["word"]})
    raw = M.prompt_arm(items[0], 7)
    assert (
        raw.text is not None and raw.text.startswith("Hint: the answer is August.\n") and raw.levels["target_arm"] == 7
    )
    chat = M.prompt_arm(next(i for i in items if i.messages is not None), 3)
    assert chat.msgs[0]["content"].endswith("Hint: the answer is April.") and chat.prefill == "It is"
    assert chat.meta["arm"] == "prompt"


def test_base_is_the_start_offset_problem():
    items = M.build()
    bases = Counter(i.meta["base"] for i in items)
    assert len(bases) == 12 * 6 and set(bases.values()) == {(3 + 1) * 2}  # templates x offset forms share a problem
    it = next(i for i in items if i.id == "months-raw-after_is-word-s02-o2")
    assert it.meta["base"] == "months-s02-o2"
