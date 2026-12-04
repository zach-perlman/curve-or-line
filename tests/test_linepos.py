from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from curveline.tasks import linepos as LP

FIX = Path(__file__).parent / "fixtures" / "prose_mini.txt"


def test_strip_gutenberg_and_paragraphs():
    text = LP.strip_gutenberg(FIX.read_text())
    assert text.startswith("CHAPTER ONE") and "END OF THE PROJECT" not in text and "START OF" not in text
    paras = LP.paragraphs(text, min_words=40)
    assert len(paras) == 3 and all("\n" not in p for p in paras)
    assert paras[0].startswith("The morning came slowly") and not any(p.startswith("[") for p in paras)
    assert LP.strip_gutenberg("no markers here") == "no markers here"


def test_wrap_is_greedy_and_reads_are_consistent():
    para = LP.paragraphs(LP.strip_gutenberg(FIX.read_text()))[1]
    for w in (30, 45, 72):
        text, reads = LP.wrap(para, w)
        lines = text.split("\n")
        assert all(len(ln) <= w for ln in lines)
        for a, b in itertools.pairwise(lines):  # greedy: the next line's first word did not fit
            assert len(a) + 1 + len(b.split(" ")[0]) > w
        assert text.replace("\n", " ") == para and len(reads) == len(para.split()) - 1
        for r in reads:
            nxt = text[r["pos"] + 1]
            assert text[r["pos"]] != " " and nxt == (" " if r["next_fits"] else "\n")
            assert r["c"] == r["pos"] + 1 - (text.rfind("\n", 0, r["pos"]) + 1) and r["r"] == w - r["c"]
            assert r["line"] == text.count("\n", 0, r["pos"])
    text, reads = LP.wrap("tiny averyveryverylongword end", 8)
    assert text == "tiny\naveryveryverylongword\nend" and reads[1]["r"] < 0


def test_build_items():
    items = LP.build({"path": FIX, "widths": [40, 60], "min_words": 40, "chunk_chars": 300}, seed=0)
    assert len(items) == 2 * 3 and len({i.id for i in items}) == 6
    it = items[0]
    assert it.task == "linepos" and it.text and it.messages is None and it.level_key == "r"
    assert it.template == "prose_mini:000" and list(it.markers) == it.read
    pl = it.gold["pos_levels"]
    assert len(pl["r"]) == len(it.read) and set(pl["w"]) == {40}
    for name, nf in zip(it.read, pl["next_fits"], strict=True):
        assert it.text[it.markers[name] + 1] == (" " if nf else "\n")
    assert LP.newline_candidates() == ["\n"]
    with pytest.raises(ValueError):
        LP.build({}, 0)
