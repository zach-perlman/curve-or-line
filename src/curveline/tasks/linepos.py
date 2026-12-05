"""Line-breaking items (the known-curve control, after Gurnee et al. / Simplex): public-domain prose hard-wrapped at
width w with greedy word wrap, read at the end of every word except the last that ends in a letter or digit.

Punctuation-final words are never read, at any level: a BPE pre-tokenizer (Qwen's) glues trailing punctuation to a
following newline (",\n"), so such a read would be dropped by the token-alignment check (prompts.make_rows) only when
the newline follows, i.e. selected on the outcome (about 30% of reads at r = 0..1, none at r >= 15; audit 4 Dec).

At a read position (the last character of a word) the next character is " " (the next word fits) or "\n".
Levels per read: c = characters since the last newline (the current line length, this word included), w, r = w - c,
next_fits, line_index (0 = first line, where the width is not yet visible) and next_len. One raw-text Item per
(chunk, width); markers p0.. hold char offsets of the reads in item.text and gold["pos_levels"] holds the aligned
per-read levels. Template (bootstrap cluster) = the source chunk.

Corpus rules after Simplex (Michaud et al. 2026, prose_character_count; review 3): paragraphs of more than 50 words,
the first 50 lines of each wrapped chunk, the first three lines never read (the width is not yet known there), and a
dense width grid. Widths are 40..100 in steps of 1: step 1 because Simplex found count-mod-2/4/8 polygons, and any
coarser step k locks c's residue mod k to r's at every level; 40..100 because then every r in 0..30 (the harvest's
levels) is reachable at every width with c = w - r >= 10, Simplex's smallest count, so every level gets the same mix of
widths, and r is not a blurred copy of c (with 5 widths r-centroids are c-centroids shifted by w, methodology review 3).
Simplex reaches 160; 100 keeps a 50-line chunk near 5,000 characters. Not reproduced: their every-token reads (we read
word ends, where the newline decision is made) and textwrap's hyphen breaks (we wrap greedily at spaces only).
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path

from curveline.tasks.base import Item

DEFAULTS: dict = {
    "path": None,  # a local plain-text file (on the box: Project Gutenberg books, stripped with strip_gutenberg)
    "widths": list(range(40, 101)),  # module docstring: step 1, every r in 0..30 at every width with c >= 10
    "min_words": 51,  # paragraphs of more than 50 words (Simplex)
    "chunk_chars": 1500,  # consecutive paragraphs are joined until a chunk has at least this many characters
    "max_chunks": 60,
    "min_line": 3,  # the first three lines are never read (Simplex)
    "max_lines": 50,  # only the first 50 wrapped lines of a chunk (Simplex)
}

_START = re.compile(r"^\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG.*$", re.IGNORECASE | re.MULTILINE)
_END = re.compile(r"^\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG.*$|^End of (the )?Project Gutenberg",
                  re.IGNORECASE | re.MULTILINE)  # fmt: skip


def strip_gutenberg(text: str) -> str:
    """The book text between Project Gutenberg's START and END markers (unchanged if the markers are missing)."""
    text = text.replace("\r\n", "\n")
    s = _START.search(text)
    if s:
        text = text[s.end() :]
    e = _END.search(text)
    if e:
        text = text[: e.start()]
    return text.strip()


def paragraphs(text: str, min_words: int = 40) -> list[str]:
    """Blank-line separated paragraphs, unwrapped to one line, without Gutenberg italics underscores or
    illustration notes; headings and short paragraphs dropped."""
    out = []
    for block in re.split(r"\n\s*\n", text):
        p = " ".join(block.replace("_", "").split())
        if not p or p.startswith("[") or len(p.split()) < min_words:
            continue
        letters = [ch for ch in p if ch.isalpha()]
        if letters and sum(ch.isupper() for ch in letters) / len(letters) > 0.5:
            continue
        out.append(p)
    return out


def chunks(paras: list[str], min_chars: int = 700) -> list[str]:
    out, cur = [], ""
    for p in paras:
        cur = f"{cur} {p}" if cur else p
        if len(cur) >= min_chars:
            out.append(cur)
            cur = ""
    return out


def wrap(text: str, w: int) -> tuple[str, list[dict]]:
    """Greedy word wrap at width w (a word longer than w gets its own line) and one record per word except the last,
    for words ending in a letter or digit (module docstring): {pos (char offset of the word's last char), c, w, r,
    next_fits, line_index, next_len}."""
    words = text.split()
    if not words:
        return "", []
    out, reads = words[0], []
    line_len, line = len(words[0]), 0
    for word, nxt in itertools.pairwise(words):
        fits = line_len + 1 + len(nxt) <= w
        if word[-1].isalnum():
            reads.append({"pos": len(out) - 1, "c": line_len, "w": w, "r": w - line_len, "next_fits": fits,
                          "line_index": line, "next_len": len(nxt)})  # fmt: skip
        if fits:
            out += " " + nxt
            line_len += 1 + len(nxt)
        else:
            out += "\n" + nxt
            line_len, line = len(nxt), line + 1
    return out, reads


def first_lines(text: str, reads: list[dict], min_line: int, max_lines: int | None) -> tuple[str, list[dict]]:
    """The text cut after its first max_lines lines, and the reads on lines min_line..max_lines-1."""
    if max_lines is not None and text.count("\n") >= max_lines:
        text = text[: [i for i, ch in enumerate(text) if ch == "\n"][max_lines - 1]]
    keep = [r for r in reads if r["line_index"] >= min_line and (max_lines is None or r["line_index"] < max_lines)]
    return text, keep


def chunk_items(chunk: str, widths: list[int], template: str, meta: dict | None = None, *, min_line: int = 0,
                max_lines: int | None = None) -> list[Item]:  # fmt: skip
    items = []
    for w in widths:
        text, reads = first_lines(*wrap(chunk, w), min_line, max_lines)
        if not reads:
            continue
        markers = {f"p{i}": r["pos"] for i, r in enumerate(reads)}
        pos_levels = {k: [r[k] for r in reads] for k in ("c", "w", "r", "next_fits", "line_index", "next_len")}
        items.append(Item(id=f"linepos-{template.replace(':', '-')}-w{w:02d}", task="linepos", template=template,
                          text=text, levels={"w": w, "n_lines": text.count("\n") + 1}, level_key="r",
                          read=list(markers), markers=markers, gold={"pos_levels": pos_levels},
                          meta={**(meta or {}), "w": w}))  # fmt: skip
    return items


def build(params: dict | None = None, seed: int = 0) -> list[Item]:
    """Items for the first max_chunks chunks of params["path"] at every width (deterministic; seed unused)."""
    p = {**DEFAULTS, **(params or {})}
    if p["path"] is None:
        raise ValueError("linepos.build needs params['path'] (a local plain-text file)")
    path = Path(p["path"])
    text = strip_gutenberg(path.read_text(encoding="utf-8"))
    chs = chunks(paragraphs(text, p["min_words"]), p["chunk_chars"])[: p["max_chunks"]]
    items: list[Item] = []
    for i, ch in enumerate(chs):
        items += chunk_items(ch, p["widths"], f"{path.stem}:{i:03d}", {"source": path.stem, "chunk": i},
                             min_line=p["min_line"], max_lines=p["max_lines"])  # fmt: skip
    return items


def newline_candidates() -> list[str]:
    """Strings for the newline readout at a read position (the alternative is " " + next word)."""
    return ["\n"]
