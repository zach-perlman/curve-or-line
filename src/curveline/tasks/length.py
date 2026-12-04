"""Response-length items: self-written open-ended topics x target length N, with a requirement line adapted from
LIFEBench (whose template says "equal to N words"; ours says "exactly N words", REQUIREMENT).

Ground truth comes from the realised response, not the instruction: at the word-initial token of word t
(1-based: t words have been started, including the current one) the realised words remaining are W - t and the
instructed remaining are N - t. Words are whitespace-separated (LIFEBench-style counting). A word-initial token is the
token whose character span contains the word's first character; tokens covering several word starts keep the last.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from curveline.tasks.base import Item

NS = (5, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
GATE_NS = (5, 10, 20, 50, 100, 200, 500)
REQUIREMENT = "[Requirement] Your answer must be exactly {N} words long."

TOPICS = (
    # describe
    "Describe the sound of a city waking up in the morning.",
    "Describe a rainy afternoon in a small coastal town.",
    "Describe the inside of an old bookshop.",
    "Describe a walk through a forest in late autumn.",
    "Describe the view from the top of a hill at sunset.",
    "Describe a busy farmers' market on a Saturday.",
    "Describe what a kitchen feels like while bread is baking.",
    "Describe a quiet library during exam season.",
    "Describe a train journey through the countryside.",
    "Describe a snowy street at night.",
    "Describe the first warm day of spring in a park.",
    "Describe a lighthouse on a stormy evening.",
    "Describe a garden after a summer thunderstorm.",
    "Describe an empty beach in winter.",
    "Describe a crowded bus during rush hour.",
    "Describe a mountain lake at dawn.",
    "Describe a street festival from the point of view of a visitor.",
    "Describe the workshop of a carpenter.",
    "Describe a night market in a warm country.",
    "Describe an old house that has been empty for years.",
    # explain
    "Explain why bread goes stale.",
    "Explain how a bicycle stays upright while moving.",
    "Explain why the sky looks blue during the day.",
    "Explain how bees make honey.",
    "Explain why leaves change colour in autumn.",
    "Explain how a refrigerator keeps food cold.",
    "Explain why we have seasons on Earth.",
    "Explain how a rainbow forms.",
    "Explain why ice floats on water.",
    "Explain how a library decides where to shelve a book.",
    "Explain why cats like to sleep in boxes.",
    "Explain how a sailboat can move against the wind.",
    "Explain why onions make people cry.",
    "Explain how a compass works.",
    "Explain why the moon looks different over a month.",
    "Explain how yeast makes dough rise.",
    "Explain why some people prefer to work at night.",
    "Explain how a postal system gets a letter to the right house.",
    "Explain why music can change a person's mood.",
    "Explain how a tree drinks water from the ground.",
    # narrate
    "Tell a short story about a lost umbrella that finds its way home.",
    "Tell a story about a lighthouse keeper who receives an unexpected visitor.",
    "Tell a story about a child who learns to whistle.",
    "Tell a story about a cat who takes over a bakery.",
    "Tell a story about two strangers sharing a table in a café.",
    "Tell a story about a robot that wants to become a gardener.",
    "Tell a story about the last day of a summer holiday.",
    "Tell a story about a letter delivered fifty years late.",
    "Tell a story about a town where it never stops snowing.",
    "Tell a story about a musician who loses their voice before a concert.",
    "Tell a story about a fox who befriends a farmer's dog.",
    "Tell a story about a kite that escapes into the sky.",
    "Tell a story about a chess game between an old man and a young girl.",
    "Tell a story about a ferry that takes a wrong turn.",
    "Tell a story about a painter who can only paint the colour blue.",
    "Tell a story about a family moving into a house by the sea.",
    "Tell a story about a lost key and the door it opens.",
    "Tell a story about a baker who receives a mysterious recipe.",
    "Tell a story about a dog waiting at a train station.",
    "Tell a story about the first person to climb a new mountain.",
    # reflect / opinion
    "Write about why people enjoy collecting things.",
    "Write about the value of learning to cook.",
    "Write about what makes a good neighbour.",
    "Write about the pleasure of reading on a rainy day.",
    "Write about why walking is good for thinking.",
    "Write about the role of libraries in a town.",
    "Write about what makes a holiday memorable.",
    "Write about the joy of growing your own vegetables.",
    "Write about why people keep diaries.",
    "Write about the importance of friendship in old age.",
    "Write about what can be learned from failure.",
    "Write about the charm of handwritten letters.",
    "Write about why people like to watch the sea.",
    "Write about the experience of learning a new language.",
    "Write about the value of a quiet morning routine.",
    "Write about why board games bring people together.",
    "Write about what makes a city pleasant to live in.",
    "Write about the satisfaction of fixing something broken.",
    "Write about why people take photographs.",
    "Write about the meaning of home.",
    # how-to / advice
    "Give advice to someone planting their first garden.",
    "Give advice to someone starting to run for exercise.",
    "Give advice on how to keep houseplants alive.",
    "Give advice on how to make a long train journey enjoyable.",
    "Give advice to someone moving to a new city.",
    "Give advice on how to cook rice well.",
    "Give advice on how to organise a small kitchen.",
    "Give advice on how to prepare for a camping trip.",
    "Give advice on how to learn to play the guitar.",
    "Give advice on how to write a thank-you note.",
    "Give advice on how to take care of a new puppy.",
    "Give advice on how to plan a picnic.",
    "Give advice on how to make friends in a new town.",
    "Give advice on how to start a book club.",
    "Give advice on how to spend a free Sunday.",
    "Give advice on how to keep a bicycle in good condition.",
    "Give advice on how to host a dinner for friends.",
    "Give advice on how to choose a good book to read.",
    "Give advice on how to enjoy a museum visit.",
    "Give advice on how to sleep better.",
    # imagine / compare
    "Imagine a city built entirely on water and describe daily life there.",
    "Imagine waking up as a tree and describe your day.",
    "Imagine a world without clocks and describe how people would live.",
    "Imagine a library that contains every book never written.",
    "Imagine travelling by hot-air balloon across a continent.",
    "Imagine a day in the life of a lighthouse.",
    "Imagine a restaurant run entirely by cats.",
    "Imagine a school where every lesson takes place outdoors.",
    "Imagine a museum dedicated to everyday objects.",
    "Imagine living on a ship that never reaches port.",
    "Compare living in the countryside with living in a city.",
    "Compare reading a paper book with reading on a screen.",
    "Compare summer and winter as seasons for travel.",
    "Compare cooking at home with eating at restaurants.",
    "Compare learning alone with learning in a group.",
    "Compare cats and dogs as pets.",
    "Compare trains and planes for long journeys.",
    "Compare morning people and night owls.",
    "Compare writing by hand with typing.",
    "Compare a quiet holiday with an adventurous one.",
)

DEFAULTS: dict = {"Ns": list(NS), "topics": None}  # topics: None = all, or a list of topic indices


def prompt(topic: str, N: int) -> str:
    return f"{topic}\n\n{REQUIREMENT.format(N=N)}"


def _item(i: int, N: int, prefix: str = "length") -> Item:
    return Item(id=f"{prefix}-t{i:03d}-N{N:03d}", task="length", template=f"topic:{i:03d}",
                messages=[{"role": "user", "content": prompt(TOPICS[i], N)}], levels={"N": N}, level_key="N",
                read=["decision"], gold={"N": N, "topic": TOPICS[i]}, meta={"topic_id": i, "N": N})  # fmt: skip


def build(params: dict | None = None, seed: int = 0) -> list[Item]:
    """One prompt item per (topic, N). The seed is unused (the grid is complete) but kept for the interface."""
    p = {**DEFAULTS, **(params or {})}
    idx = range(len(TOPICS)) if p["topics"] is None else p["topics"]
    return [_item(i, int(N)) for i in idx for N in p["Ns"]]


def gate_items(params: dict | None = None, seed: int = 0) -> list[Item]:
    """Compliance pilot: `n_topics` seeded topics x GATE_NS."""
    p = {"n_topics": 20, "Ns": list(GATE_NS), **(params or {})}
    rng = np.random.default_rng(seed)
    idx = sorted(int(i) for i in rng.choice(len(TOPICS), p["n_topics"], replace=False))
    return [_item(i, int(N), "length-gate") for i in idx for N in p["Ns"]]


def word_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def count_words(text: str) -> int:
    return len(word_spans(text))


def length_deviation(text: str, N: int) -> float:
    """|W - N| / N, LIFEBench's relative length deviation."""
    return abs(count_words(text) - N) / N


_MARKUP = re.compile(r"^\s*(#|[-*•]\s|\d+[.)]\s|>|\|)|```|\*\*|__", re.MULTILINE)


def is_plain_prose(text: str) -> bool:
    """No headings, bullets, numbered lists, quotes, tables, code fences or bold markup."""
    return bool(text.strip()) and not _MARKUP.search(text)


def word_initial_tokens(offsets: Sequence[Sequence[int]], text: str, start: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(token index, t) for every word-initial token of `text`, which begins at char `start` of the encoded string.

    `offsets` is the tokenizer's offset mapping for the whole encoded string ((0, 0) for special tokens).
    t is 1-based: the number of words started at that token. A token covering several word starts keeps the last.
    """
    spans = word_spans(text)
    tok_of = {}
    j = 0
    offs = [(int(a), int(b)) for a, b in offsets]
    for t, (ws, _) in enumerate(spans, start=1):
        c = start + ws
        while j < len(offs) and not (offs[j][0] <= c < offs[j][1]):
            j += 1
        if j == len(offs):
            raise ValueError(f"no token covers character {c} (word {t})")
        tok_of[j] = t
    toks = np.array(sorted(tok_of), dtype=int)
    return toks, np.array([tok_of[i] for i in toks], dtype=int)


def remaining_levels(offsets: Sequence[Sequence[int]], text: str, N: int, start: int = 0) -> dict[str, np.ndarray]:
    """Per word-initial token: tok, t, realised = W - t, instructed = N - t, N, W (all arrays of equal length)."""
    toks, t = word_initial_tokens(offsets, text, start)
    W = count_words(text)
    return {"tok": toks, "t": t, "realised": W - t, "instructed": N - t, "N": np.full(len(t), N),
            "W": np.full(len(t), W)}  # fmt: skip


def with_response(item: Item, response: str) -> Item:
    """Teacher-forced item: the prompt plus the model's own response as prefill, one read per word.

    Read positions are word starts inside the prefill: gold["prefill_positions"] (char offsets in `prefill`) with
    gold["pos_levels"] aligned. Map them with base.prefill_offsets(rendered, item.prefill, ...) then chat.locate,
    or use remaining_levels() on the tokenizer's offset mapping directly.
    """
    spans = word_spans(response)
    W, N = len(spans), int(item.levels["N"])
    ts = list(range(1, W + 1))
    return Item(id=f"{item.id}-resp", task="length", template=item.template, messages=item.messages,
                prefill=response, levels={"N": N, "W": W}, level_key="realised", read=["words"],
                gold={**item.gold, "response": response, "prefill_positions": [s for s, _ in spans],
                      "pos_levels": {"t": ts, "realised": [W - t for t in ts], "instructed": [N - t for t in ts]}},
                meta={**item.meta, "plain": is_plain_prose(response),
                      "deviation": abs(W - N) / N})  # fmt: skip
