"""Held-out QA items for the capability-damage metric: short factual questions with one-word answers, never used
in any fit. Scored as top-1 next-token accuracy against the first token of the answer (with or without a leading
space), read after "Answer:" (a prefill for chat models, the end of the raw text for base models).

The facts are deliberately easy (capitals, opposites, common knowledge): the metric asks how much an edit costs a
model on things it knows, beside the KL on neutral prompts. Every gold answer is one word (no "Buenos Aires" or
"Carbon dioxide": their first token would be scored as the whole answer), so the scored first token starts the whole
answer. No answer is one a model usually writes after an article: "The Sun" or "The Atlantic" would put " The" first,
which says nothing about the answer, so such items are left out rather than " The" accepted.
"""

from __future__ import annotations

from curveline.tasks.base import Item

CAPITALS = (
    ("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Portugal", "Lisbon"),
    ("Austria", "Vienna"), ("Hungary", "Budapest"), ("Poland", "Warsaw"), ("Greece", "Athens"), ("Ireland", "Dublin"),
    ("Norway", "Oslo"), ("Sweden", "Stockholm"), ("Finland", "Helsinki"), ("Denmark", "Copenhagen"),
    ("Russia", "Moscow"), ("Ukraine", "Kyiv"), ("Egypt", "Cairo"), ("Kenya", "Nairobi"), ("Japan", "Tokyo"),
    ("China", "Beijing"), ("Thailand", "Bangkok"), ("Indonesia", "Jakarta"), ("Peru", "Lima"), ("Chile", "Santiago"),
    ("Cuba", "Havana"), ("Canada", "Ottawa"), ("Australia", "Canberra"), ("Turkey", "Ankara"), ("Iran", "Tehran"),
    ("Iraq", "Baghdad"), ("Belgium", "Brussels"), ("the Netherlands", "Amsterdam"), ("Switzerland", "Bern"),
    ("the Czech Republic", "Prague"), ("Romania", "Bucharest"), ("Bulgaria", "Sofia"), ("Serbia", "Belgrade"),
    ("Croatia", "Zagreb"), ("Senegal", "Dakar"), ("Colombia", "Bogota"), ("Venezuela", "Caracas"),
    ("New Zealand", "Wellington"), ("Vietnam", "Hanoi"), ("the Philippines", "Manila"), ("South Korea", "Seoul"),
    ("Pakistan", "Islamabad"), ("Afghanistan", "Kabul"), ("Nepal", "Kathmandu"), ("the United Kingdom", "London"),
    ("Nigeria", "Abuja"), ("Ghana", "Accra"), ("Morocco", "Rabat"), ("Tunisia", "Tunis"), ("Iceland", "Reykjavik"),
    ("Scotland", "Edinburgh"), ("Wales", "Cardiff"), ("Israel", "Jerusalem"), ("Lebanon", "Beirut"),
    ("Syria", "Damascus"), ("Saudi Arabia", "Riyadh"),
)  # fmt: skip
OPPOSITES = (
    ("hot", "cold"), ("up", "down"), ("black", "white"), ("day", "night"), ("big", "small"), ("fast", "slow"),
    ("open", "closed"), ("early", "late"), ("left", "right"), ("young", "old"), ("rich", "poor"), ("wet", "dry"),
    ("happy", "sad"), ("heavy", "light"), ("full", "empty"), ("north", "south"), ("east", "west"), ("win", "lose"),
    ("buy", "sell"), ("true", "false"),
)  # fmt: skip
FACTS = (
    ("What colour is the sky on a clear day?", "Blue"), ("What colour is grass?", "Green"),
    ("What is frozen water called?", "Ice"), ("What do bees make?", "Honey"),
    ("Which planet is known as the Red Planet?", "Mars"), ("What is the largest planet in the Solar System?", "Jupiter"),
    ("Which season comes after winter?", "Spring"), ("Which animal is known as the king of the jungle?", "Lion"),
    ("Who wrote Hamlet?", "Shakespeare"), ("What colour is a ripe banana?", "Yellow"),
    ("Which language is spoken in Brazil?", "Portuguese"), ("Which animal is known as man's best friend?", "Dog"),
    ("What is the first month of the year?", "January"), ("Which day of the week comes just before Sunday?", "Saturday"),
    ("Which metal is liquid at room temperature?", "Mercury"), ("What is the longest river in Egypt?", "Nile"),
    ("What instrument has 88 keys?", "Piano"), ("Which continent is Kenya in?", "Africa"),
    ("Which element has the chemical symbol O?", "Oxygen"), ("Which bird is a symbol of peace?", "Dove"),
)  # fmt: skip


def questions() -> list[tuple[str, str, str]]:
    """(id, question, one-word answer) for every QA item (100)."""
    out = [(f"qa-capital-{i:02d}", f"What is the capital of {c}?", a) for i, (c, a) in enumerate(CAPITALS)]
    out += [(f"qa-opposite-{i:02d}", f"What is the opposite of {w}?", a.capitalize()) for i, (w, a) in enumerate(OPPOSITES)]  # fmt: skip
    out += [(f"qa-fact-{i:02d}", q, a) for i, (q, a) in enumerate(FACTS)]
    return out


def build(params: dict | None = None, seed: int = 0) -> list[Item]:
    """Chat items (one user turn, prefill "Answer:") for the first params["n"] questions (default all); the raw-text
    form for base models is pipeline's job (as for neutral prompts). Deterministic; seed unused."""
    n = (params or {}).get("n")
    out = []
    for qid, q, a in questions()[:n]:
        out.append(Item(id=qid, task="qa", template=qid.rsplit("-", 1)[0],
                        messages=[{"role": "user", "content": f"Answer with one word. {q}"}], prefill="Answer:",
                        levels={"qa": 0}, level_key="qa", read=["decision"], gold={"answer": a}, meta={}))  # fmt: skip
    return out
