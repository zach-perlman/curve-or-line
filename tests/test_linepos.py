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
        assert text.replace("\n", " ") == para and len(reads) == sum(x[-1].isalnum() for x in para.split()[:-1])
        for r in reads:
            nxt = text[r["pos"] + 1]
            assert text[r["pos"]].isalnum() and nxt == (" " if r["next_fits"] else "\n")
            assert r["c"] == r["pos"] + 1 - (text.rfind("\n", 0, r["pos"]) + 1) and r["r"] == w - r["c"]
            assert r["line_index"] == text.count("\n", 0, r["pos"])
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


def test_reads_do_not_depend_on_what_follows_them():
    """Audit 4 Dec: a word is read iff it ends in a letter or digit, so the same words are read at every width,
    whether a newline or a space follows them."""
    para = " ".join(LP.paragraphs(LP.strip_gutenberg(FIX.read_text())))
    words = para.split()
    read_words = set()
    for w in range(20, 95, 5):
        text, reads = LP.wrap(para, w)
        last = {k - 1: i for i, k in enumerate(_word_ends(text, words))}
        read_words.add(tuple(last[r["pos"]] for r in reads))
    assert read_words == {tuple(i for i, x in enumerate(words[:-1]) if x[-1].isalnum())}


def _word_ends(text: str, words: list[str]) -> list[int]:
    out, k = [], 0
    for word in words:
        k = text.index(word, k) + len(word)
        out.append(k)
    return out


def test_simplex_corpus_rules_skip_three_lines_and_cap_fifty():
    """Review 3, after Simplex: reads start on line 3 and stop after line 49; widths 40..100 in steps of 1 reach
    every r in 0..30 with c >= 10."""
    assert LP.DEFAULTS["widths"] == list(range(40, 101)) and LP.DEFAULTS["min_line"] == 3
    assert all(w - r >= 10 for w in LP.DEFAULTS["widths"] for r in range(31))
    para = " ".join(LP.paragraphs(LP.strip_gutenberg(FIX.read_text())))
    full = LP.chunk_items(para, [20], "t")[0]
    cut = LP.chunk_items(para, [20], "t", min_line=3, max_lines=6)[0]
    lines = cut.gold["pos_levels"]["line_index"]
    assert cut.text is not None and full.text is not None
    assert min(lines) == 3 and max(lines) == 5 and cut.text.count("\n") == 5 and full.text.startswith(cut.text)
    assert set(cut.gold["pos_levels"]) == {"c", "w", "r", "next_fits", "line_index", "next_len"}
    for name, c, r in zip(cut.read, cut.gold["pos_levels"]["c"], cut.gold["pos_levels"]["r"], strict=True):
        assert c + r == 20 and cut.text[cut.markers[name]].isalnum()
    assert LP.chunk_items("one two three", [20], "t", min_line=3) == []  # no line past the skipped ones
