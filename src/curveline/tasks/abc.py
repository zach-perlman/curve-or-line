"""Synthetic ABC tunes (own generator; never TheSession, IrishMAN, ABC-Eval or Essen), a bar parser/validator,
teacher-forced raw-text items and one-note perturbations.

Units: durations are in 1/48 of a whole note (L:1/8, so an eighth note is 6, a triplet eighth 4, a sixteenth 3).
Per character c of the tune, `parse` gives the duration left in the current bar after reading text[:c + 1]
(a note is credited at its last character), the bars left in the strain (pickup bars do not count), the
characters since the last bar line, and whether c ends a note. Read positions are note ends: the token holding a
note's last character, where the next token chooses between more music and "|".
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from curveline.tasks.base import Item

UNIT = 6  # 1/48 units in one L:1/8 note
METERS = {"2/4": 24, "3/4": 36, "4/4": 48, "6/8": 36, "9/8": 54, "12/8": 72}
RHYTHM = {"2/4": "polka", "3/4": "waltz", "4/4": "reel", "6/8": "jig", "9/8": "slip jig", "12/8": "slide"}
KEYS = ("G", "D", "A", "C", "F", "Em", "Ador", "Bm")
PITCHES = ("C", "D", "E", "F", "G", "A", "B", "c", "d", "e", "f", "g", "a", "b")
SUFFIX = {3: "/", 6: "", 9: "3/2", 12: "2", 18: "3", 24: "4", 36: "6"}
# One-beat rhythm cells: (pattern, durations). "n" is a plain note slot; ">"/"<" broken rhythm; "(3" a triplet.
SIMPLE_CELLS = (("nn", (6, 6)), ("N2", (12,)), ("n>n", (9, 3)), ("n<n", (3, 9)), ("n/n/n", (3, 3, 6)),
                ("nn/n/", (6, 3, 3)), ("(3nnn", (4, 4, 4)), ("zn", (6, 6)))  # fmt: skip
COMPOUND_CELLS = (("nnn", (6, 6, 6)), ("N2n", (12, 6)), ("nN2", (6, 12)), ("N3", (18,)), ("n>nn", (9, 3, 6)),
                  ("n/n/nn", (3, 3, 6, 6)), ("znn", (6, 6, 6)))  # fmt: skip
_ADJ = [
    "Crooked",
    "Silver",
    "Lonesome",
    "Merry",
    "Windy",
    "Green",
    "Humours",
    "Rocky",
    "Bonny",
    "Hollow",
    "Long",
    "Wandering",
]
_NOUN = ["Road", "Gate", "Harbour", "Meadow", "Lark", "Mill", "Bridge", "Island", "Piper", "Ferry", "Hill", "Glen"]


# ---------------------------------------------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------------------------------------------


def _beat(meter: str) -> int:
    return 18 if meter.endswith("/8") else 12


class _Melody:
    def __init__(self, rng: np.random.Generator) -> None:
        self.rng, self.i = rng, int(rng.integers(4, 10))

    def note(self, dur: int | None, p_acc: float = 0.08, p_grace: float = 0.04) -> str:
        self.i = int(np.clip(self.i + int(self.rng.integers(-2, 3)), 0, len(PITCHES) - 1))
        s = PITCHES[self.i]
        if self.rng.random() < p_acc:
            s = "^_="[int(self.rng.integers(3))] + s
        if self.rng.random() < p_grace:
            s = "{" + PITCHES[min(self.i + 1, len(PITCHES) - 1)] + "}" + s
        return s + ("" if dur is None else SUFFIX[dur])


def _cell(pattern: str, durs: tuple[int, ...], mel: _Melody) -> str:
    """Render a rhythm cell: plain slots take their written suffix; broken/triplet notes stay unsuffixed."""
    out, i, d = "", 0, iter(durs)
    while i < len(pattern):
        ch = pattern[i]
        if pattern.startswith("(3", i):
            out += "(3"
            i += 2
            continue
        if ch in "<>":
            out += ch
            i += 1
            continue
        if ch == "n":
            dur = next(d)
            plain = "<" not in pattern and ">" not in pattern and "(3" not in pattern
            if pattern[i + 1 : i + 2] == "/":
                out += mel.note(None) + "/"
                i += 2
                continue
            out += mel.note(dur if plain else None)
        elif ch == "N":
            out += mel.note(int(pattern[i + 1]) * UNIT)
            next(d)
            i += 1
        elif ch == "z":
            out += "z" + SUFFIX[next(d)]
        i += 1
    return out


def bar_text(meter: str, length: int, mel: _Melody, rng: np.random.Generator, p_space: float = 0.5) -> str:
    """One bar of `length` units: beat cells, an occasional long note, random spacing between beat groups."""
    beat = _beat(meter)
    cells = SIMPLE_CELLS if beat == 12 else COMPOUND_CELLS
    groups, left = [], length
    while left > 0:
        if left < beat:  # pickup remainder: plain eighths
            groups.append("".join(mel.note(UNIT) for _ in range(left // UNIT)))
            break
        if left >= 2 * beat and rng.random() < 0.15:  # a long note over two beats
            pair = (18, 6) if beat == 12 else (24, 12)
            groups.append(mel.note(2 * beat) if rng.random() < 0.5 else mel.note(pair[0]) + mel.note(pair[1]))
            left -= 2 * beat
            continue
        pat, durs = cells[int(rng.integers(len(cells)))]
        groups.append(_cell(pat, durs, mel))
        left -= beat
    sep = [" " if rng.random() < p_space else "" for _ in groups[1:]]
    text = groups[0] + "".join(s + g for s, g in zip(sep, groups[1:], strict=True))
    if rng.random() < 0.25:
        text = '"' + ("G", "D", "Em", "C", "Am", "A")[int(rng.integers(6))] + '"' + text
    return text


def generate_tune(rng: np.random.Generator, meter: str, *, n_strains: int = 2, bars: Sequence[int] = (8,),
                  pickup: bool = False, repeats: bool = True, index: int = 1) -> str:  # fmt: skip
    """A tune with n_strains strains of `bars[s]` bars, line breaks every four bars, optional pickup and repeats."""
    mel, bar_len = _Melody(rng), METERS[meter]
    title = f"The {_ADJ[int(rng.integers(len(_ADJ)))]} {_NOUN[int(rng.integers(len(_NOUN)))]}"
    key = KEYS[int(rng.integers(len(KEYS)))]
    head = f"X:{index}\nT:{title}\nR:{RHYTHM[meter]}\nM:{meter}\nL:1/8\nK:{key}\n"
    body = ""
    if pickup:
        body += bar_text(meter, _beat(meter) // (1 if rng.random() < 0.5 else 2) // UNIT * UNIT, mel, rng)
    for s in range(n_strains):
        n = bars[s % len(bars)]
        body += "|:" if repeats else ("|" if s == 0 else "")
        for b in range(n):
            body += bar_text(meter, bar_len, mel, rng)
            last = b == n - 1
            body += (":|" if repeats else ("|]" if s == n_strains - 1 else "||")) if last else "|"
            if (b + 1) % 4 == 0 and not (last and s == n_strains - 1):
                body += "\n"
    return head + body + "\n"


# ---------------------------------------------------------------------------------------------------------------
# Parser / validator
# ---------------------------------------------------------------------------------------------------------------

_TOKEN = re.compile(
    r"(?P<bar>\|\]|\|\||:\|:|:\|\|?|\|:|::|\|)"
    r'|(?P<chord>"[^"]*")|(?P<grace>\{[^}]*\})|(?P<tuplet>\((?P<p>[2-9]))'
    r"|(?P<note>(?P<acc>[_^=]*)(?P<pitch>[A-Ga-gz])(?P<oct>[,']*)(?P<num>\d*)(?P<slash>/*)(?P<den>\d*))"
    r"|(?P<broken>[<>])|(?P<skip>[\s~\-.])"
)
_TUPLET_Q = {2: 3, 3: 2, 4: 3, 5: 2, 6: 2, 7: 2, 8: 3, 9: 2}
_END_BARS = (":|", ":||", "||", "|]", ":|:", "::")


@dataclass
class Parsed:
    """Per-character arrays (NaN in the header) and the bar table of one tune."""

    dur_left: np.ndarray
    bars_left: np.ndarray
    chars_since_bar: np.ndarray
    note_end: np.ndarray  # bool: last character of a note or rest
    in_pickup: np.ndarray  # bool
    bar_len: int
    bars: list[dict] = field(default_factory=list)  # strain, index, start, end, total, valid, kind

    @property
    def valid(self) -> bool:
        return all(b["valid"] for b in self.bars)


def _header(text: str) -> tuple[int, dict[str, str]]:
    """Body start (char after the K: line) and header fields."""
    fields, pos = {}, 0
    for line in text.splitlines(keepends=True):
        m = re.match(r"^([A-Za-z]):(.*)$", line.rstrip("\n"))
        if not m:
            break
        fields[m.group(1)] = m.group(2).strip()
        pos += len(line)
        if m.group(1) == "K":
            break
    if "M" not in fields:
        raise ValueError("tune has no M: field")
    return pos, fields


def _duration(m: re.Match) -> Fraction:
    num = int(m.group("num")) if m.group("num") else 1
    slash = m.group("slash")
    if not slash:
        return Fraction(num)
    den = int(m.group("den")) if m.group("den") else 2 ** len(slash)
    return Fraction(num, den)


def _events(text: str, start: int) -> list[dict]:
    """Tokens of the tune body with final note durations (1/48 units) after broken rhythms and tuplets.

    Notes carry "mod": True when a tuplet or broken rhythm changed their written duration.
    """
    events: list[dict] = []
    pending_broken: str | None = None
    tuplet_left, tuplet_mult = 0, Fraction(1)
    pos = start
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise ValueError(f"unsupported ABC syntax at {pos}: {text[pos : pos + 10]!r}")
        kind = next(k for k in ("bar", "chord", "grace", "tuplet", "note", "broken", "skip") if m.group(k) is not None)
        ev = {"kind": kind, "start": m.start(), "end": m.end(), "text": m.group()}
        if kind == "note":
            d = _duration(m) * UNIT
            ev["mod"] = bool(tuplet_left or pending_broken)
            ev["plain"] = m.group("pitch") != "z" and not m.group("num") and not m.group("slash")
            if tuplet_left:
                d *= tuplet_mult
                tuplet_left -= 1
            if pending_broken:
                d *= Fraction(1, 2) if pending_broken == ">" else Fraction(3, 2)
                pending_broken = None
            ev["dur"] = d
        elif kind == "broken":
            prev = next((e for e in reversed(events) if e["kind"] == "note"), None)
            if prev is None:
                raise ValueError(f"broken rhythm without a preceding note at {m.start()}")
            prev["dur"] *= Fraction(3, 2) if m.group() == ">" else Fraction(1, 2)
            prev["mod"] = True
            pending_broken = m.group()
        elif kind == "tuplet":
            p = int(m.group("p"))
            tuplet_left, tuplet_mult = p, Fraction(_TUPLET_Q[p], p)
        events.append(ev)
        pos = m.end()
    return events


def parse(text: str) -> Parsed:
    """Duration left in the bar, bars left in the strain and bar validity for every character of an ABC tune."""
    start, fields = _header(text)
    if fields.get("L", "1/8") != "1/8":
        raise ValueError(f"only L:1/8 is supported, got {fields.get('L')!r}")
    meter = fields["M"]
    if meter not in METERS:
        raise ValueError(f"unsupported meter {meter!r}")
    bar_len = METERS[meter]
    events = _events(text, start)
    # pass 2: bars (only segments with notes count) and strains; every event learns the bar it belongs to
    bars: list[dict] = []
    open_bar: dict = {"strain": 0, "start": start, "total": Fraction(0), "notes": 0}
    strain = 0
    for ev in events:
        if ev["kind"] == "bar":
            ev["closes"] = None
            if open_bar["notes"]:
                bars.append({**open_bar, "end": ev["start"]})
                ev["closes"] = len(bars) - 1
            if ev["text"] in _END_BARS and bars and bars[-1]["strain"] == strain:
                strain += 1
            open_bar = {"strain": strain, "start": ev["end"], "total": Fraction(0), "notes": 0}
        else:
            if ev["kind"] == "note":
                open_bar["total"] += ev["dur"]
                open_bar["notes"] += 1
        ev["bar"] = len(bars)  # index the open bar gets if it has notes
    if open_bar["notes"]:
        bars.append({**open_bar, "end": len(text)})
    n_full: dict[int, int] = {}
    for i, bar in enumerate(bars):
        bar["kind"] = "pickup" if i == 0 and bar["total"] < bar_len else "full"
        bar["valid"] = bar["kind"] == "pickup" or bar["total"] == bar_len
        bar["total"] = float(bar["total"])
        bar["index"] = n_full.get(bar["strain"], 0) if bar["kind"] == "full" else -1
        if bar["kind"] == "full":
            n_full[bar["strain"]] = bar["index"] + 1
        del bar["notes"]

    def left_in_strain(j: int, closed: bool) -> float:
        if j >= len(bars):
            return 0.0
        bar = bars[j]
        return float(n_full.get(bar["strain"], 0) - max(bar["index"], 0) - (closed and bar["kind"] == "full"))

    # pass 3: per-character arrays
    n = len(text)
    dur_left, bars_left, since = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    note_end, in_pickup = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    cur, consumed, last_bar = -1, Fraction(0), start - 1
    for ev in events:
        span = range(ev["start"], ev["end"])
        if ev["kind"] == "bar":
            closed = ev["closes"]
            bl = left_in_strain(closed, True) if closed is not None else left_in_strain(ev["bar"], False)
            for c in span:
                dur_left[c], bars_left[c], since[c] = bar_len, bl, 0
            last_bar = ev["end"] - 1
            continue
        j = ev["bar"]
        if j != cur:
            cur, consumed = j, Fraction(0)
        bar = bars[j] if j < len(bars) else None
        cap = bar["total"] if bar is not None and bar["kind"] == "pickup" else bar_len
        for c in span:
            if ev["kind"] == "note" and c == ev["end"] - 1:
                consumed += ev["dur"]
                note_end[c] = True
            dur_left[c] = cap - float(consumed)
            bars_left[c] = left_in_strain(j, False)
            since[c] = c - last_bar
            in_pickup[c] = bar is not None and bar["kind"] == "pickup"
    return Parsed(dur_left, bars_left, since, note_end, in_pickup, bar_len, bars)


def validate(text: str) -> list[dict]:
    """Invalid bars (duration differs from the meter; a leading short bar is a valid pickup)."""
    return [b for b in parse(text).bars if not b["valid"]]


# ---------------------------------------------------------------------------------------------------------------
# Items, perturbations, covariates
# ---------------------------------------------------------------------------------------------------------------


def tune_item(text: str, item_id: str, meta: dict) -> Item:
    """Teacher-forced raw-text item: one read per note end (markers p0..), per-read levels in gold["pos_levels"]."""
    ps = parse(text)
    pos = [int(c) for c in np.flatnonzero(ps.note_end)]
    bar_len = ps.bar_len
    dl = [float(ps.dur_left[c]) for c in pos]
    pos_levels = {
        "dur_left": dl,
        "bars_left": [float(ps.bars_left[c]) for c in pos],
        "chars_since_bar": [float(ps.chars_since_bar[c]) for c in pos],
        "phase": [(bar_len - d) / bar_len for d in dl],
        "in_pickup": [bool(ps.in_pickup[c]) for c in pos],
        "bar_complete": [d == 0 for d in dl],
    }
    markers = {f"p{i}": c for i, c in enumerate(pos)}
    n_bars = max((b["index"] + 1 for b in ps.bars), default=0)
    return Item(id=item_id, task="abc", template=meta.get("tune", item_id), text=text,
                levels={"bar_len": bar_len, "n_bars": n_bars, "n_reads": len(pos)}, level_key="dur_left",
                read=list(markers), markers=markers,
                gold={"pos_levels": pos_levels, "valid": ps.valid, "invalid_bars": [b for b in ps.bars if not b["valid"]]},
                meta={**meta, "bar_len": bar_len})  # fmt: skip


def perturb(text: str, op: str, rng: np.random.Generator) -> tuple[str, dict]:
    """Insert or delete one plain eighth note inside a random full bar (not in a triplet or broken pair).

    Returns (new text, info) with info = {op, bar, char, dur}: char is where the change happened, dur the duration
    change in 1/48 units (+6 insert, -6 delete). The bar line does not move, so that bar becomes invalid.
    """
    ps = parse(text)
    full = [b for i, b in enumerate(ps.bars) if b["kind"] == "full" and i > 0]  # a short first bar reads as a pickup
    start, _ = _header(text)
    plain = [e for e in _events(text, start) if e["kind"] == "note" and e["plain"] and not e["mod"]]
    rng_bars = [int(i) for i in rng.permutation(len(full))]
    for bi in rng_bars:
        b = full[bi]
        cands = [e for e in plain if b["start"] <= e["start"] and e["end"] <= b["end"]]
        if not cands:
            continue
        e = cands[int(rng.integers(len(cands)))]
        info = {"op": op, "bar": b["index"], "strain": b["strain"], "char": e["start"]}
        if op == "insert":
            new = PITCHES[int(rng.integers(len(PITCHES)))]
            return text[: e["start"]] + new + text[e["start"] :], {**info, "dur": UNIT}
        if op == "delete":
            return text[: e["start"]] + text[e["end"] :], {**info, "dur": -UNIT}
        raise ValueError(f"op must be 'insert' or 'delete', got {op!r}")
    raise ValueError("no plain eighth note to perturb")


def tokens_since_bar(offsets: Sequence[Sequence[int]], text: str) -> np.ndarray:
    """Per token: tokens since the last token containing a bar-line character ("|"); -1 before the first."""
    out = np.full(len(offsets), -1, dtype=int)
    last = None
    for i, (a, b) in enumerate(offsets):
        if last is not None:
            out[i] = i - last
        if b > a and "|" in text[a:b]:
            last = i
            out[i] = 0
    return out


def aligned(offsets: Sequence[Sequence[int]], positions: Sequence[int]) -> np.ndarray:
    """Whether a token ends exactly after each char position (a note end is a clean token boundary)."""
    ends = {int(b) for a, b in offsets if b > a}
    return np.array([p + 1 in ends for p in positions], dtype=bool)


DEFAULTS: dict = {
    "tunes_per_meter": 40,
    "meters": list(METERS),
    "p_sixteen": 0.3,  # strains of 16 bars instead of 8
    "p_pickup": 0.5,
    "p_repeats": 0.8,
    "perturb_frac": 0.25,  # tunes that also get one insert and one delete variant (causal check)
}


def build(params: dict | None = None, seed: int = 0) -> list[Item]:
    p = {**DEFAULTS, **(params or {})}
    rng = np.random.default_rng(seed)
    items: list[Item] = []
    idx = 0
    for meter in p["meters"]:
        for _ in range(p["tunes_per_meter"]):
            idx += 1
            bars = (16 if rng.random() < p["p_sixteen"] else 8,)
            pickup = bool(rng.random() < p["p_pickup"])
            repeats = bool(rng.random() < p["p_repeats"])
            text = generate_tune(rng, meter, bars=bars, pickup=pickup, repeats=repeats, index=idx)
            tune = f"abc-{idx:04d}"
            meta = {"tune": tune, "meter": meter, "rhythm": RHYTHM[meter], "strain_bars": bars[0], "pickup": pickup,
                    "repeats": repeats, "perturb": None}  # fmt: skip
            items.append(tune_item(text, tune, meta))
            if rng.random() < p["perturb_frac"]:
                for op in ("insert", "delete"):
                    new, info = perturb(text, op, rng)
                    items.append(tune_item(new, f"{tune}-{op}", {**meta, "perturb": info}))
    return items


def gate_items(params: dict | None = None, seed: int = 0) -> list[Item]:
    """Teacher-forced pilot: ~20 unperturbed tunes per meter."""
    return build({"tunes_per_meter": 20, "perturb_frac": 0.0, **(params or {})}, seed)
