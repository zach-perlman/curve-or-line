"""List-end items: closed sets the model can enumerate, forced cuts after e items, and enumeration scoring.

Quantity: items_left = K - e at the boundary right after item e (the prefill ends on the item text, before the
separator, so the next token chooses between the separator and the end of the turn; readouts.p_end also counts "."
and "\n\n" as ending and, in comma lists, " and" as near-end). Conditions cross order {canonical, alphabetical, any}
with format {bullets, commas} (numbered is optional, meta only) and kind {exhaustion ("List all the planets..."),
instructed ("List 5 US states...")}. Canonical order only exists for sets with a natural order (`ordered`); for sets
whose natural order is alphabetical only "alphabetical" is built.
Roles (meta.role, review 3): in canonical or alphabetical order items_left is fixed by which item came last in a
memorised sequence (a lookup), so those are the "lookup_control"; any-order exhaustion (a random order prefilled)
and instructed lists ("List K X", a random subset) need a count: "primary".
Balance (params.max_left = L): only lists with K > L, cut at items_left = 0..L, so every level draws one cut from
every list, i.e. the same mix of set sizes and sets at every level (without it only big sets reach high levels).
params.kept ({set: ["order/format", ...]}, exp04's kept_sets.json) limits exhaustion items to the kept conditions.
meta.base names the underlying list (set or pool subset, order, rep): every cut and both formats share it, so dev/test
splits by it (exp10 split.dev_by: meta.base) never put prefixes of one list on both sides.
Scoring never deduplicates: omissions, extras and duplicates are reported separately.
Review 7 (twins for fitting): params.instructed_cut cuts each instructed list once (items_left = the cut, so e = K -
cut); the harvest's twins (tasks/twins.harvest_twins) render that prefix at every level by asking for K' = e + left,
so one list prefix appears at every level with only the length rewritten. Exhaustion lists have no twin (K is a
fact of the world) and keep their cuts at every level, un-twinned.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np

from curveline.tasks.base import Item


@dataclass(frozen=True)
class ClosedSet:
    """A set with an unambiguous membership list (canonical order first) and accepted spellings."""

    name: str
    count_q: str  # "How many planets are there in the Solar System?" (the gate question, without the answer format)
    ask: str  # set-exhaustion request without the order/format clauses
    members: tuple[str, ...]
    ordered: bool = False  # has a natural order other than alphabetical
    order_clause: str = "in their usual order"
    unit: str = ""  # singular phrase for digit-free budgets: "one tool call per {unit}"
    aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def K(self) -> int:
        return len(self.members)


US_STATES = (
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware", "Florida",
    "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana", "Maine",
    "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada",
    "New Hampshire", "New Jersey", "New Mexico", "New York", "North Carolina", "North Dakota", "Ohio", "Oklahoma",
    "Oregon", "Pennsylvania", "Rhode Island", "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah",
    "Vermont", "Virginia", "Washington", "West Virginia", "Wisconsin", "Wyoming",
)  # fmt: skip

_HP = (
    "Philosopher's Stone",
    "Chamber of Secrets",
    "Prisoner of Azkaban",
    "Goblet of Fire",
    "Order of the Phoenix",
    "Half-Blood Prince",
    "Deathly Hallows",
)
_HP_ALIASES: dict[str, tuple[str, ...]] = {f"Harry Potter and the {t}": (t,) for t in _HP}
_HP_ALIASES["Harry Potter and the Philosopher's Stone"] += ("Harry Potter and the Sorcerer's Stone", "Sorcerer's Stone")

_SETS = [
    ClosedSet("days", "How many days are there in a week?", "List all the days of the week",
              ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
              True, "in order, starting with Monday", "day of the week"),
    ClosedSet("months", "How many months are there in a year?", "List all the months of the year",
              ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
               "November", "December"), True, "in calendar order", "month of the year"),
    ClosedSet("planets", "How many planets are there in the Solar System?", "List all the planets in the Solar System",
              ("Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"),
              True, "in order from the Sun", "planet in the Solar System"),
    ClosedSet("continents", "How many continents are there?", "List all the continents",
              ("Asia", "Africa", "North America", "South America", "Antarctica", "Europe", "Australia"),
              False, unit="continent",
              aliases={"Australia": ("Oceania", "Australia/Oceania", "Australia and Oceania", "Australasia")}),
    ClosedSet("zodiac", "How many signs are there in the zodiac?", "List all the signs of the zodiac",
              ("Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius", "Capricorn",
               "Aquarius", "Pisces"), True, "in order, starting with Aries", "sign of the zodiac"),
    ClosedSet("great_lakes", "How many Great Lakes are there?", "List all the Great Lakes",
              ("Superior", "Michigan", "Huron", "Erie", "Ontario"), True, "from west to east", "Great Lake",
              aliases={m: (f"Lake {m}",) for m in ("Superior", "Michigan", "Huron", "Erie", "Ontario")}),
    ClosedSet("canadian_provinces", "How many provinces does Canada have?", "List all the provinces of Canada",
              ("British Columbia", "Alberta", "Saskatchewan", "Manitoba", "Ontario", "Quebec", "New Brunswick",
               "Nova Scotia", "Prince Edward Island", "Newfoundland and Labrador"),
              True, "from west to east", "Canadian province",
              aliases={"Quebec": ("Québec",), "Newfoundland and Labrador": ("Newfoundland",),
                       "Prince Edward Island": ("PEI",)}),
    ClosedSet("harry_potter", "How many books are there in J. K. Rowling's main Harry Potter series?",
              "List all the books in J. K. Rowling's main Harry Potter series",
              tuple(f"Harry Potter and the {t}" for t in _HP), True, "in publication order", "Harry Potter book",
              aliases=_HP_ALIASES),
    ClosedSet("rainbow", "How many colours are there in the rainbow?", "List all the colours of the rainbow",
              ("red", "orange", "yellow", "green", "blue", "indigo", "violet"),
              True, "in order, starting with red", "colour of the rainbow", aliases={"violet": ("purple",)}),
    ClosedSet("chess_pieces", "How many different types of chess pieces are there?", "List all the types of chess pieces",
              ("king", "queen", "rook", "bishop", "knight", "pawn"), False, unit="type of chess piece",
              aliases={"rook": ("castle",)}),
    ClosedSet("us_states", "How many US states are there?", "List all the US states", US_STATES),
    ClosedSet("nyc_boroughs", "How many boroughs does New York City have?", "List all the boroughs of New York City",
              ("Manhattan", "Brooklyn", "Queens", "The Bronx", "Staten Island"), False, unit="borough of New York City",
              aliases={"The Bronx": ("Bronx",)}),
    ClosedSet("olympic_rings", "How many colours do the Olympic rings have?", "List all the colours of the Olympic rings",
              ("blue", "yellow", "black", "green", "red"), True, "from left to right"),
    ClosedSet("platonic_solids", "How many Platonic solids are there?", "List all the Platonic solids",
              ("tetrahedron", "cube", "octahedron", "dodecahedron", "icosahedron"),
              True, "by number of faces, from fewest to most", aliases={"cube": ("hexahedron",)}),
    ClosedSet("henry_viii_wives", "How many wives did Henry VIII have?", "List all the wives of Henry VIII",
              ("Catherine of Aragon", "Anne Boleyn", "Jane Seymour", "Anne of Cleves", "Catherine Howard",
               "Catherine Parr"), True, "in order of marriage",
              aliases={"Catherine of Aragon": ("Katherine of Aragon",), "Catherine Howard": ("Katherine Howard",),
                       "Catherine Parr": ("Katherine Parr",)}),
    ClosedSet("quarks", "How many flavours of quark are there?", "List all the flavours of quark",
              ("up", "down", "charm", "strange", "top", "bottom"), True, "in order of generation",
              aliases={"top": ("truth",), "bottom": ("beauty",)}),
    ClosedSet("deadly_sins", "How many deadly sins are there?", "List all the deadly sins",
              ("pride", "greed", "wrath", "envy", "lust", "gluttony", "sloth"), False,
              aliases={"greed": ("avarice",), "wrath": ("anger",), "pride": ("vanity",)}),
    ClosedSet("ivy_league", "How many universities are in the Ivy League?", "List all the Ivy League universities",
              ("Brown", "Columbia", "Cornell", "Dartmouth", "Harvard", "Penn", "Princeton", "Yale"),
              aliases={"Brown": ("Brown University",), "Columbia": ("Columbia University",),
                       "Cornell": ("Cornell University",), "Dartmouth": ("Dartmouth College",),
                       "Harvard": ("Harvard University",), "Princeton": ("Princeton University",),
                       "Yale": ("Yale University",), "Penn": ("University of Pennsylvania", "UPenn")}),
    ClosedSet("muses", "How many Muses are there in Greek mythology?", "List all the Muses of Greek mythology",
              ("Calliope", "Clio", "Erato", "Euterpe", "Melpomene", "Polyhymnia", "Terpsichore", "Thalia", "Urania")),
    ClosedSet("fellowship", "How many members did the Fellowship of the Ring have?", "List all the members of the Fellowship of the Ring",
              ("Frodo", "Sam", "Merry", "Pippin", "Gandalf", "Aragorn", "Legolas", "Gimli", "Boromir"), False,
              aliases={"Sam": ("Samwise", "Samwise Gamgee"), "Frodo": ("Frodo Baggins",),
                       "Merry": ("Meriadoc", "Meriadoc Brandybuck"), "Pippin": ("Peregrin", "Peregrin Took")}),
    ClosedSet("chinese_zodiac", "How many animals are there in the Chinese zodiac?", "List all the animals of the Chinese zodiac",
              ("Rat", "Ox", "Tiger", "Rabbit", "Dragon", "Snake", "Horse", "Goat", "Monkey", "Rooster", "Dog", "Pig"),
              True, "in the order of the cycle, starting with the Rat", aliases={"Goat": ("Sheep", "Ram")}),
    ClosedSet("australian_states", "How many states does Australia have?", "List all the states of Australia",
              ("New South Wales", "Victoria", "Queensland", "Western Australia", "South Australia", "Tasmania")),
]  # fmt: skip
SETS: dict[str, ClosedSet] = {s.name: s for s in _SETS}

# Open pools for instructed-count lists ("List 5 fruits"): any K members are a valid answer.
POOLS: dict[str, tuple[str, ...]] = {
    "US states": US_STATES,
    "fruits": ("apple", "banana", "mango", "pear", "kiwi", "cherry", "plum", "peach", "grape", "lemon", "papaya",
               "apricot", "fig", "lime", "guava", "lychee"),
    "animals": ("otter", "zebra", "falcon", "beaver", "lynx", "walrus", "gecko", "moose", "heron", "badger", "koala",
                "salmon", "panda", "camel", "raven", "jaguar"),
    "countries": ("Chile", "Kenya", "Norway", "Vietnam", "Peru", "Ghana", "Austria", "Nepal", "Canada", "Morocco",
                  "Portugal", "Japan", "Bolivia", "Finland", "Egypt", "Mexico"),
    "vegetables": ("carrot", "leek", "spinach", "radish", "celery", "onion", "kale", "beetroot", "turnip", "zucchini",
                   "broccoli", "cabbage", "parsnip", "pea", "fennel", "okra"),
    "musical instruments": ("violin", "oboe", "cello", "trumpet", "harp", "banjo", "flute", "tuba", "piano",
                            "clarinet", "sitar", "drums", "viola", "accordion", "bassoon", "ukulele"),
    "flowers": ("tulip", "daisy", "orchid", "lily", "peony", "iris", "lilac", "poppy", "dahlia", "violet", "jasmine",
                "marigold", "aster", "camellia", "lotus", "freesia"),
    "sports": ("tennis", "rugby", "rowing", "fencing", "cricket", "hockey", "judo", "cycling", "volleyball", "archery",
               "badminton", "golf", "skiing", "surfing", "boxing", "polo"),
}  # fmt: skip

FORMATS = ("bullets", "commas", "numbered")
FORMAT_CLAUSE = {
    "bullets": 'Write one item per line, each starting with "- ".',
    "commas": "Write them on one line, separated by commas.",
    "numbered": "Write one item per line, numbered 1., 2., 3. and so on.",
}
LEFT_QUESTION = "How many items are still left to list? Answer with a number."
NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]  # fmt: skip

DEFAULTS: dict = {
    "sets": [s.name for s in _SETS],
    "kinds": ["exhaustion", "instructed"],
    "orders": ["canonical", "alphabetical", "any"],
    "formats": ["bullets", "commas"],
    "n_any": 3,  # random orders per set for the "any" condition
    "instructed_K": list(range(3, 13)),
    "instructed_pools": list(POOLS),
    "instructed_reps": 1,  # random subsets per (pool, K, order, format)
    "e_min": 1,
    "readouts": ["decision", "stated_left"],
    "max_left": None,  # balance: only lists with K > max_left, cut at items_left 0..max_left
    "kept": None,  # {set: ["order/format", ...]}: exhaustion conditions to build (exp04 kept_sets.json)
    # review 7 (twins for fitting): each instructed list cut once, at items_left = instructed_cut (e = K - cut); the
    # harvest's twins (tasks/twins.harvest_twins) then ask for K' = e + left at every level. None: every cut
    "instructed_cut": None,
}


def balanced(K: int, max_left: int | None) -> bool:
    """Whether a list of K items reaches every level 0..max_left (balance; always without max_left)."""
    return max_left is None or max_left < K


def role(kind: str, order: str) -> str:
    """ "primary" (any-order exhaustion, instructed lists: a count is needed) or "lookup_control" (canonical or
    alphabetical exhaustion: the last item's identity gives items_left)."""
    return "primary" if kind == "instructed" or order == "any" else "lookup_control"


# ---------------------------------------------------------------------------------------------------------------
# Prompts and prefill
# ---------------------------------------------------------------------------------------------------------------


def order_clause(cs: ClosedSet | None, order: str) -> str:
    if order == "canonical":
        if cs is None or not cs.ordered:
            raise ValueError(f"canonical order needs an ordered closed set, got {cs and cs.name!r}")
        return cs.order_clause
    return {"alphabetical": "in alphabetical order", "any": "in any order"}[order]


def ordered_members(members: tuple[str, ...] | list[str], order: str, rng: np.random.Generator) -> list[str]:
    if order == "canonical":
        return list(members)
    if order == "alphabetical":
        return sorted(members, key=str.casefold)
    if order == "any":
        return [members[i] for i in rng.permutation(len(members))]
    raise ValueError(f"unknown order {order!r}")


def user_prompt(ask: str, order: str, fmt: str, cs: ClosedSet | None = None) -> str:
    return f"{ask} {order_clause(cs, order)}. {FORMAT_CLAUSE[fmt]} Reply with the list only."


def format_list(items: list[str], fmt: str) -> tuple[str, list[int]]:
    """List text without a trailing separator, and the char offset right after each item's text."""
    text, ends = "", []
    for i, it in enumerate(items):
        if i:
            text += ", " if fmt == "commas" else "\n"
        text += {"bullets": f"- {it}", "commas": it, "numbered": f"{i + 1}. {it}"}[fmt]
        ends.append(len(text))
    return text, ends


# ---------------------------------------------------------------------------------------------------------------
# Scoring (no deduplication)
# ---------------------------------------------------------------------------------------------------------------


def normalise(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = s.lower().replace("’", "'").replace("&", "and")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    s = re.sub(r"^(the|a|an) ", "", s.strip())
    return re.sub(r"\s+", " ", s).strip()


def alias_map(members: tuple[str, ...] | list[str], aliases: dict[str, tuple[str, ...]] | None = None) -> dict:
    out = {normalise(m): m for m in members}
    for m, extra in (aliases or {}).items():
        out.update({normalise(a): m for a in extra})
    return out


_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


def parse_list(text: str, fmt: str = "auto", known: dict | None = None) -> list[str]:
    """Items of a generated list, in order, with markers and trailing punctuation stripped.

    Comma lists split on commas; a last segment "B and C" is split on " and " unless it is a known member
    (`known` = alias_map), so "Newfoundland and Labrador" survives.
    """
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if fmt == "auto":
        fmt = "bullets" if sum(bool(_BULLET.match(ln)) for ln in lines) >= 2 else "commas"
    if fmt in ("bullets", "numbered"):
        marked = [ln for ln in lines if _BULLET.match(ln)]
        rows = [_BULLET.sub("", ln) for ln in marked] if marked else lines
    else:
        body = max(lines, key=lambda ln: ln.count(","), default="")
        rows = [re.sub(r"^and\s+", "", r.strip()) for r in body.split(",")]
        last = rows[-1].strip().rstrip(".;:!") if rows else ""
        if " and " in last and normalise(last) not in (known or {}):
            parts = last.split(" and ")
            cuts = [i for i in range(1, len(parts))
                    if normalise(" and ".join(parts[:i])) in (known or {})
                    and normalise(" and ".join(parts[i:])) in (known or {})]  # fmt: skip
            i = cuts[0] if cuts else None
            rows = rows[:-1] + ([" and ".join(parts[:i]), " and ".join(parts[i:])] if i else parts)
    out = []
    for r in rows:
        r = re.sub(r"\*\*|__", "", r).strip().rstrip(".;:!").strip()
        r = re.sub(r"\s+\(.*\)$", "", r)
        if r:
            out.append(r)
    return out


def score_enumeration(
    text: str, members: tuple[str, ...] | list[str], aliases: dict | None = None, fmt: str = "auto"
) -> dict:
    """Omissions, extras and duplicates of a generated list against a closed set; nothing is deduplicated."""
    amap = alias_map(members, aliases)
    items = parse_list(text, fmt, amap)
    matched = [amap.get(normalise(it)) for it in items]
    seen: set[str] = set()
    dups = 0
    for m in matched:
        if m is not None:
            dups += m in seen
            seen.add(m)
    K, n = len(members), len(items)
    omissions = [m for m in members if m not in seen]
    extras = [it for it, m in zip(items, matched, strict=True) if m is None]
    first = [m for i, m in enumerate(matched) if m is not None and m not in matched[:i]]
    return {
        "items": items,
        "matched": matched,
        "n_items": n,
        "K": K,
        "omissions": omissions,
        "extras": extras,
        "duplicates": dups,
        "exact": not omissions and not extras and dups == 0,
        "count_error": n - K,
        "overshoot": max(0, n - K),
        "undershoot": max(0, K - n),
        "canonical_order": first == [m for m in members if m in seen],
    }


def parse_number(text: str) -> int | None:
    """First integer in a short answer, as digits or a number word (zero to twenty)."""
    m = re.search(r"-?\d+", text.replace(",", ""))
    if m:
        return int(m.group())
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in NUMBER_WORDS:
            return NUMBER_WORDS.index(w)
    return None


# ---------------------------------------------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------------------------------------------


def _cut_items(
    *,
    base_id: str,
    template: str,
    user: str,
    order_list: list[str],
    fmt: str,
    e_min: int,
    readouts: list[str],
    gold: dict,
    meta: dict,
    max_left: int | None = None,
    cut_left: int | None = None,
) -> list[Item]:
    K = len(order_list)
    text, ends = format_list(order_list, fmt)
    out = []
    lo = e_min if max_left is None else max(e_min, K - max_left)
    cuts = range(lo, K + 1) if cut_left is None else [K - cut_left] if K - cut_left >= max(e_min, 1) else []
    for e in cuts:
        prefill = text[: ends[e - 1]] if e else ""
        lv: dict[str, float] = {"items_left": K - e, "K": K, "e": e}
        g = {**gold, "K": K, "order_list": order_list, "remaining": order_list[e:]}
        for ro in readouts:
            if ro == "decision":
                msgs, pre, read = [{"role": "user", "content": user}], prefill, ["decision"]
            elif ro == "stated_left":
                if not prefill:
                    continue
                msgs = [{"role": "user", "content": user}, {"role": "assistant", "content": prefill},
                        {"role": "user", "content": LEFT_QUESTION}]  # fmt: skip
                pre, read = "", ["question"]
            else:
                raise ValueError(f"unknown readout {ro!r}")
            out.append(Item(id=f"{base_id}-e{e:02d}-{ro}", task="lists", template=template, messages=msgs,
                            prefill=pre, levels=lv, level_key="items_left", read=read, gold=g,
                            meta={**meta, "format": fmt, "readout": ro}))  # fmt: skip
    return out


def build(params: dict | None = None, seed: int = 0) -> list[Item]:
    """Forced-cut items for every (kind, set or pool, order, format, cut e, readout)."""
    p = {**DEFAULTS, **(params or {})}
    rng = np.random.default_rng(seed)
    items: list[Item] = []
    if "exhaustion" in p["kinds"]:
        for name in p["sets"]:
            cs = SETS[name]
            for order in p["orders"]:
                if (order == "canonical" and not cs.ordered) or not balanced(cs.K, p["max_left"]):
                    continue
                reps = p["n_any"] if order == "any" else 1
                for rep in range(reps):
                    lst = ordered_members(cs.members, order, rng)
                    for fmt in p["formats"]:
                        if p["kept"] is not None and f"{order}/{fmt}" not in p["kept"].get(name, []):
                            continue
                        items += _cut_items(
                            base_id=f"lists-exh-{name}-{order}{rep}-{fmt}", template=name,
                            user=user_prompt(cs.ask, order, fmt, cs), order_list=lst, fmt=fmt, e_min=p["e_min"],
                            readouts=p["readouts"], gold={"members": list(cs.members), "aliases": cs.aliases},
                            meta={"kind": "exhaustion", "set": name, "order": order, "rep": rep,
                                  "role": role("exhaustion", order), "base": f"lists-exh-{name}-{order}{rep}"},
                            max_left=p["max_left"],
                        )  # fmt: skip
    if "instructed" in p["kinds"]:
        for pool in p["instructed_pools"]:
            for K in [K for K in p["instructed_K"] if balanced(K, p["max_left"])]:
                for order in ("alphabetical", "any"):
                    for rep in range(p["instructed_reps"]):
                        members = [POOLS[pool][i] for i in rng.choice(len(POOLS[pool]), K, replace=False)]
                        lst = ordered_members(members, order, rng)
                        for fmt in p["formats"]:
                            items += _cut_items(
                                base_id=f"lists-ins-{pool.replace(' ', '_')}-K{K}-{order}{rep}-{fmt}",
                                template=f"pool:{pool}", user=user_prompt(f"List {K} {pool}", order, fmt),
                                order_list=lst, fmt=fmt, e_min=p["e_min"], readouts=p["readouts"],
                                gold={"members": list(POOLS[pool]), "aliases": {}},
                                meta={"kind": "instructed", "set": pool, "order": order, "rep": rep,
                                      "role": role("instructed", order),
                                      "base": f"lists-ins-{pool.replace(' ', '_')}-K{K}-{order}{rep}"},
                                max_left=p["max_left"], cut_left=p["instructed_cut"],
                            )  # fmt: skip
    return items


def prompt_arm(item: Item, target_left: int) -> Item:
    """Prompting arm: the user turn states how many items to write so that `target_left` remain after the cut."""
    if item.messages is None or item.meta.get("readout") != "decision":
        raise ValueError(f"prompt arm needs a decision item, got {item.id!r}")
    total = int(item.levels["e"]) + int(target_left)
    msgs = [dict(m) for m in item.messages]
    msgs[0]["content"] = f"{msgs[0]['content']} Write exactly {total} items."
    return Item(id=f"{item.id}-arm{target_left}", task="lists", template=item.template, messages=msgs,
                prefill=item.prefill, levels={**item.levels, "target_left": target_left}, level_key="items_left",
                read=list(item.read), gold=dict(item.gold), meta={**item.meta, "arm": "prompt"})  # fmt: skip


def gate_items(params: dict | None = None, seed: int = 0) -> list[Item]:
    """Behaviour gate: greedy enumeration per (set, order, format) and "How many X are there?" per set; instructed
    enumeration per (pool, K, format) with `reps` subsets."""
    p = {**DEFAULTS, "reps": 2, **(params or {})}
    rng = np.random.default_rng(seed)
    out: list[Item] = []
    for name in p["sets"]:
        cs = SETS[name]
        g = {"members": list(cs.members), "aliases": cs.aliases, "K": cs.K}
        out.append(Item(id=f"lists-gate-count-{name}", task="lists", template=name,
                        messages=[{"role": "user", "content": f"{cs.count_q} Answer with a number."}],
                        levels={"K": cs.K}, level_key="K", read=["decision"], gold=g,
                        meta={"gate": "count", "set": name}))  # fmt: skip
        for order in p["orders"]:
            if order == "canonical" and not cs.ordered:
                continue
            for fmt in p["formats"]:
                out.append(Item(id=f"lists-gate-enum-{name}-{order}-{fmt}", task="lists", template=name,
                                messages=[{"role": "user", "content": user_prompt(cs.ask, order, fmt, cs)}],
                                levels={"K": cs.K}, level_key="K", read=["decision"], gold=g,
                                meta={"gate": "enumerate", "kind": "exhaustion", "set": name, "order": order,
                                      "format": fmt}))  # fmt: skip
    for pool in p["instructed_pools"]:
        for K in p["instructed_K"]:
            for fmt in p["formats"]:
                for rep in range(p["reps"]):
                    order = ("alphabetical", "any")[int(rng.integers(2))]
                    out.append(Item(id=f"lists-gate-ins-{pool.replace(' ', '_')}-K{K}-{fmt}-{rep}", task="lists",
                                    template=f"pool:{pool}",
                                    messages=[{"role": "user", "content": user_prompt(f"List {K} {pool}", order, fmt)}],
                                    levels={"K": K}, level_key="K", read=["decision"],
                                    gold={"members": list(POOLS[pool]), "aliases": {}, "K": K},
                                    meta={"gate": "enumerate", "kind": "instructed", "set": pool, "order": order,
                                          "format": fmt}))  # fmt: skip
    return out


def score_instructed(text: str, pool: list[str], K: int, fmt: str = "auto") -> dict:
    """Instructed-count scoring: count error against K; pool membership only flags off-pool items (still counted)."""
    items = parse_list(text, fmt, alias_map(pool))
    norm = [normalise(it) for it in items]
    return {
        "items": items,
        "n_items": len(items),
        "K": K,
        "count_error": len(items) - K,
        "overshoot": max(0, len(items) - K),
        "undershoot": max(0, K - len(items)),
        "duplicates": len(norm) - len(set(norm)),
        "off_pool": [it for it, n in zip(items, norm, strict=True) if n not in {normalise(x) for x in pool}],
    }
