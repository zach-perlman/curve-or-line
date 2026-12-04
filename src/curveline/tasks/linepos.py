"""Line-breaking items (the known-curve control, after Gurnee et al. / Simplex): public-domain prose hard-wrapped at
width w with greedy word wrap, read at the end of every word except the last that ends in a letter or digit.

Punctuation-final words are never read, at any level: a BPE pre-tokenizer (Qwen's) glues trailing punctuation to a
following newline (",\n"), so such a read would be dropped by the token-alignment check (prompts.make_rows) only when
the newline follows, i.e. selected on the outcome (about 30% of reads at r = 0..1, none at r >= 15; audit 4 Dec).

At a read position (the last character of a word) the next character is " " (the next word fits) or "\n".
Levels per read: c = characters since the last newline (the current line length, this word included), w, r = w - c,
next_fits, line (0 = first line, where the width is not yet visible) and next_len. One raw-text Item per
(chunk, width); markers p0.. hold char offsets of the reads in item.text and gold["pos_levels"] holds the aligned
per-read levels. Template (bootstrap cluster) = the source chunk.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path

from curveline.tasks.base import Item

DEFAULTS: dict = {
    "path": None,  # a local plain-text file (on the box: Project Gutenberg books, stripped with strip_gutenberg)
    "widths": list(range(30, 95, 5)),
    "min_words": 40,  # paragraphs shorter than this are dropped
    "chunk_chars": 700,  # consecutive paragraphs are joined until a chunk has at least this many characters
    "max_chunks": 60,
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
    next_fits, line, next_len}."""
    words = text.split()
    if not words:
        return "", []
    out, reads = words[0], []
    line_len, line = len(words[0]), 0
    for word, nxt in itertools.pairwise(words):
        fits = line_len + 1 + len(nxt) <= w
        if word[-1].isalnum():
            reads.append({"pos": len(out) - 1, "c": line_len, "w": w, "r": w - line_len, "next_fits": fits,
                          "line": line, "next_len": len(nxt)})  # fmt: skip
        if fits:
            out += " " + nxt
            line_len += 1 + len(nxt)
        else:
            out += "\n" + nxt
            line_len, line = len(nxt), line + 1
    return out, reads


def chunk_items(chunk: str, widths: list[int], template: str, meta: dict | None = None) -> list[Item]:
    items = []
    for w in widths:
        text, reads = wrap(chunk, w)
        markers = {f"p{i}": r["pos"] for i, r in enumerate(reads)}
        pos_levels = {k: [r[k] for r in reads] for k in ("c", "w", "r", "next_fits", "line", "next_len")}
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
        items += chunk_items(ch, p["widths"], f"{path.stem}:{i:03d}", {"source": path.stem, "chunk": i})
    return items


def newline_candidates() -> list[str]:
    """Strings for the newline readout at a read position (the alternative is " " + next word)."""
    return ["\n"]
