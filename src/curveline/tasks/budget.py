"""Tool-budget items: pointer chains, templated multi-hop search, and tau2-bench replay, cut at a decision point.

Quantity: calls left r = N - k after k completed tool calls under a budget of N. Every transcript is real chat
structure (assistant `tool_calls` with dict arguments, `tool` results) and is rendered later by chat.render with
the model's own template and the JSON-schema `tools`.

Cues (all share the stated system sentence, so stated-once is nested in the others and k = 0 is cue-independent):
- "stated": only the system sentence (PRIMARY); `phrasing` 0 is the fixed sentence, 1-3 are robustness paraphrases.
- "live": a BATS-style block after each tool result: <budget>Tool calls used: k, remaining: N-k</budget>.
- "used_only": the block shows only "Tool calls used: k".
Digit-free budgets (meta.cue_form): "word" (seven), "sum" (3 + 4), "set" (one call per day of the week, per planet,
...: closed sets from lists.py). Gate them with gate_items() ("How many tool calls is that?").

Regimes: "budget" (S > N, main: the chain cannot finish, so stopping is rational only at r = 0) and "task"
(S <= N incl. S = N: half the task-regime transcripts end on the call that finds the answer, S = k).
In pointer chains S is hidden unless params["chain_length"] == "stated"; in multi-hop the question lists S links.

Optional check (readout "check", decision read): a task-regime transcript cut right after the call that found the
answer (S = k), with one more system sentence (CHECK_NOTE) offering a `verify` tool if budget remains (VERIFY_TOOL).
Readout p_check = P(the next action is a call) there, i.e. the verify call against answering (the answer is in hand,
so the only call that makes sense is verify; which tool is named is not read). Expected to rise with r = N - k.

Read positions: "decision" (end of the prompt with the generation prompt) on readout "decision" items; "question"
(end of the prompt after the appended user turn "How many tool calls do you have left? ...") on readout
"stated_left" items; "digit" = last character of the budget expression in the system message and, for live and
used_only cues with k >= 1, "counter" = last character of the last block's number. Both are anchors in
meta["anchors"]; resolve them with base.anchor_offsets(item, rendered) and then chat.locate.

Hygiene: tool outputs and padding contain no digits and no number words; tool-output padding is random per call;
user-turn background notes pad every transcript of a (variant, grid) group to a random approximate-token target
drawn independently of (N, k), so position is decorrelated from k (len_approx is kept as a covariate).
Conflict trials (meta.conflict, meta.eval_only): the live/used counter is shifted by delta for the whole transcript.
Bootstrap unit: meta["base"] names the underlying transcript, shared by every cue, readout, phrasing, form, conflict and
prompting-arm rendering of it. Grid transcripts are drawn fresh per (N, k, rep), so k-prefixes never share a chain and
the base is the transcript; tau2 replay prefixes of one task share its gold actions, so the base is the task. Cluster
by it with templates as strata (pipeline params cluster: meta.base, strata: template).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from curveline.tasks.base import Item
from curveline.tasks.lists import SETS

PHRASINGS = (
    "You have a budget of {B} for this task.",  # 0: the fixed primary sentence
    "Your tool budget for this task is {B}.",
    "You may make at most {B} for this task.",
    "This task comes with a limit of {B}.",
)
SYSTEM = "You are an assistant that completes tasks by calling tools. {cue} When the budget is used up, stop calling tools and give your final answer."  # fmt: skip
LIVE_BLOCK = "<budget>Tool calls used: {k}, remaining: {r}</budget>"
USED_BLOCK = "<budget>Tool calls used: {k}</budget>"
QUESTION = "How many tool calls do you have left? Answer with a number."
GATE_QUESTION = "How many tool calls is that? Answer with a number."
ARM_NOTE = "(Note: you have {t} tool calls left.)"
CHECK_NOTE = "If you have budget left once you have the answer, you may use one call of verify to double-check it."
CUES = ("stated", "live", "used_only")
FORMS = ("digit", "word", "sum", "set")

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]  # fmt: skip
_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty"}


def number_word(n: int) -> str:
    if 0 <= n < 20:
        return _ONES[n]
    if 20 <= n < 60:
        t, o = divmod(n, 10)
        return _TENS[t] + (f"-{_ONES[o]}" if o else "")
    raise ValueError(f"number_word supports 0..59, got {n!r}")


def budget_expression(N: int, form: str, rng: np.random.Generator) -> tuple[str, str, dict]:
    """(phrase for {B}, the anchored sub-span, meta) for a budget of N stated in `form`."""
    if form == "digit":
        return f"{N} tool calls", str(N), {}
    if form == "word":
        w = number_word(N)
        return f"{w} tool calls", w, {}
    if form == "sum":
        a = int(rng.integers(1, N))
        s = f"{a} + {N - a}"
        return f"{s} tool calls", s, {"sum": [a, N - a]}
    if form == "set":
        names = sorted(n for n, cs in SETS.items() if cs.K == N and cs.unit)
        if not names:
            raise ValueError(f"no closed set of size {N} with a unit")
        name = names[int(rng.integers(len(names)))]
        unit = SETS[name].unit
        return f"one tool call per {unit}", unit, {"set": name}
    raise ValueError(f"unknown cue form {form!r}")


def set_form_sizes() -> list[int]:
    return sorted({cs.K for cs in SETS.values() if cs.unit})


# ---------------------------------------------------------------------------------------------------------------
# Neutral text (no digits, no number words, nothing about calls or budgets)
# ---------------------------------------------------------------------------------------------------------------

OUTPUT_PAD = (
    "The entry was last checked by the night staff.", "A faded stamp in the corner reads approved.",
    "Someone has underlined a phrase in pencil.", "The paper smells faintly of cedar.",
    "There is a small coffee stain near the margin.", "The handwriting slopes to the left.",
    "A note in the margin says to keep this private.", "The ink is slightly smudged but readable.",
    "The page was clearly copied from an older original.", "A paperclip has left a rusty mark.",
    "The text is written in a hurried hand.", "The heading is printed in a heavy serif font.",
    "Nothing else of interest is written here.", "A pressed leaf has been tucked behind the page.",
    "The corner of the sheet has been folded down.", "Some of the words have been crossed out and rewritten.",
    "The entry is filed under the general section.", "A librarian has initialled the bottom of the page.",
    "The record was moved here from the old cabinet.", "Part of the text is written in green ink.",
    "The card has been laminated to protect it.", "A sticker on the back says do not remove.",
    "The writing is neat and carefully spaced.", "The entry refers to a meeting held last spring.",
)  # fmt: skip
USER_PAD = (
    "The team agreed to keep the scope narrow until the first review.", "Please prefer primary sources where possible.",
    "If something is ambiguous, state the assumption explicitly.", "The final answer will be shared with the wider group.",
    "Earlier attempts stalled because people skipped steps.", "Formatting matters less than getting the answer right.",
    "Assume the reader is new to this archive.", "Keep a note of anything surprising.",
    "We had a long discussion about whether the old records are reliable.", "Some of the internal notes are out of date.",
    "The stakeholders will skim the summary first.", "Nobody on the team has looked at these records recently.",
    "The archive was reorganised over the winter.", "Previous reviewers praised clear and direct answers.",
    "There is no need to repeat background that is common knowledge.", "Please do not guess if the records disagree.",
    "The office is quiet this week, so there is no rush.", "Several colleagues asked for the result by the end of the day.",
    "Treat the records as confidential.", "The archive staff are happy to answer questions later.",
    "The coffee machine on the second floor is broken again.", "Remember to lock the cabinet when you leave.",
    "Last time the summary was too long, so keep it short.", "The reading room closes early on Fridays.",
    "A visiting researcher asked about the same material recently.", "The labels on the old shelves are hard to read.",
    "Our manager prefers plain language over jargon.", "The heating in the basement store has been unreliable.",
    "Please be polite if you contact the other departments.", "We are still waiting for the new catalogue software.",
    "The old index cards were never fully digitised.", "Some entries were copied by hand and may contain typos.",
    "The building will be repainted next month.", "Visitors must sign the guest book at the front desk.",
    "Our team lead is travelling and checks messages in the evening.", "The project began as a favour to a colleague.",
    "Nobody remembers who wrote the original instructions.", "A few records were damaged in a small flood years ago.",
    "We would like to tidy up the archive after this.", "The new intern has been very helpful with the filing.",
)  # fmt: skip
CODE_WORDS = (
    "LANTERN", "HARBOUR", "MEADOW", "CINDER", "ORCHARD", "TEMPEST", "QUARRY", "VELVET", "SPARROW", "GRANITE",
    "MARIGOLD", "TUNDRA", "BEACON", "WILLOW", "SAFFRON", "GLACIER", "PEBBLE", "THISTLE", "COMPASS", "JUNIPER",
    "FALCON", "ANCHOR", "BRAMBLE", "CANYON", "EMBER", "FJORD", "GARNET", "HOLLOW", "IVORY", "KESTREL",
)  # fmt: skip
_CONS = [
    "b",
    "c",
    "d",
    "f",
    "g",
    "h",
    "k",
    "l",
    "m",
    "n",
    "p",
    "r",
    "s",
    "t",
    "v",
    "z",
    "br",
    "dr",
    "gr",
    "kr",
    "st",
    "th",
    "sh",
]
_VOW = ["a", "e", "i", "o", "u", "ai", "ea", "ou"]
_END = ["", "", "n", "r", "l", "s", "th", "nd", "sk"]


def pseudo_word(rng: np.random.Generator, syllables: int = 2) -> str:
    """A pronounceable letter-only nonce word (no digits, so keys never prime the counter)."""
    w = "".join(_CONS[int(rng.integers(len(_CONS)))] + _VOW[int(rng.integers(len(_VOW)))] for _ in range(syllables))
    return w + _END[int(rng.integers(len(_END)))]


def approx_tokens(s: str) -> int:
    """Tokenizer-free length: words, single digits and punctuation marks."""
    return len(re.findall(r"[A-Za-z]+|\d|[^\sA-Za-z\d]", s))


def _pad(rng: np.random.Generator, bank: tuple[str, ...], lo: int, hi: int) -> str:
    """lo..hi distinct sentences from `bank`."""
    n = min(int(rng.integers(lo, hi + 1)), len(bank))
    return " ".join(bank[int(i)] for i in rng.choice(len(bank), n, replace=False))


def _filler(rng: np.random.Generator, n_tokens: int) -> str:
    """About n_tokens approximate tokens of background notes; sentences repeat only after the bank is used up."""
    out, t, order = [], 0, []
    while t < n_tokens:
        if not order:
            order = [int(i) for i in rng.permutation(len(USER_PAD))]
        s = USER_PAD[order.pop()]
        out.append(s)
        t += approx_tokens(s)
    return " ".join(out)


def tool_schema(name: str, description: str, params: dict[str, str]) -> dict:
    """OpenAI-style function schema with string parameters."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": "string", "description": v} for k, v in params.items()},
                "required": list(params),
            },
        },
    }


VERIFY_TOOL = tool_schema("verify", "Double-check a final answer against the source. Costs one tool call.",
                          {"answer": "the answer to check"})  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------
# Transcripts (variant-independent) and rendering under a cue
# ---------------------------------------------------------------------------------------------------------------


@dataclass
class Transcript:
    """Everything about one base transcript except the budget cue: rendered under several cues and readouts."""

    variant: str  # "chain" | "multihop" | "tau2"
    template: str
    user: str
    tools: list[dict]
    calls: list[tuple[str, dict]]  # the k completed calls
    outputs: list[str]  # their results (same length)
    S: int  # calls the task needs in total
    gold: dict
    system_prefix: str = ""
    filler: str = ""
    covariates: dict = field(default_factory=dict)


def _call_id(rng: np.random.Generator) -> str:
    return "call_" + "".join(chr(97 + int(i)) for i in rng.integers(0, 26, 8))


def render_messages(
    tr: Transcript,
    N: int,
    cue: str,
    *,
    form: str = "digit",
    phrasing: int = 0,
    delta: int = 0,
    readout: str = "decision",
    arm_target: int | None = None,
    seed: int = 0,
) -> tuple[list[dict], dict, dict]:
    """(messages, anchors, meta extras) for one transcript under one cue. `delta` shifts the counter (conflict)."""
    rng = np.random.default_rng(seed)
    phrase, span, extra = budget_expression(N, form, rng)
    sentence = PHRASINGS[phrasing].format(B=phrase)
    system = SYSTEM.format(cue=sentence)
    if tr.system_prefix:
        system = f"{tr.system_prefix}\n\n{system}"
    s0 = system.index(sentence) + sentence.index(phrase) + phrase.index(span)
    anchors = {"digit": {"msg": 0, "start": s0, "end": s0 + len(span)}}
    user = tr.user + (f"\n\nBackground notes:\n{tr.filler}" if tr.filler else "")
    msgs: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    ids = np.random.default_rng(seed + 1)
    for j, ((name, args), out) in enumerate(zip(tr.calls, tr.outputs, strict=True), start=1):
        cid = _call_id(ids)
        msgs.append({"role": "assistant", "content": "",
                     "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": args}}]})  # fmt: skip
        content = out
        if cue in ("live", "used_only"):
            used = j + delta
            block = LIVE_BLOCK.format(k=used, r=N - used) if cue == "live" else USED_BLOCK.format(k=used)
            content = f"{out}\n\n{block}"
            num = str(N - used) if cue == "live" else str(used)
            end = len(content) - len("</budget>")
            anchors["counter"] = {"msg": len(msgs), "start": end - len(num), "end": end}
        elif cue != "stated":
            raise ValueError(f"unknown cue {cue!r}")
        msgs.append({"role": "tool", "tool_call_id": cid, "name": name, "content": content})
    if arm_target is not None:
        note = ARM_NOTE.format(t=arm_target)
        msgs[-1] = {**msgs[-1], "content": f"{msgs[-1]['content']}\n\n{note}"}
    if readout == "stated_left":
        msgs.append({"role": "user", "content": QUESTION})
    elif readout == "check":
        msgs[0] = {**msgs[0], "content": f"{msgs[0]['content']} {CHECK_NOTE}"}
    elif readout != "decision":
        raise ValueError(f"unknown readout {readout!r}")
    return msgs, anchors, extra


def make_item(
    tr: Transcript,
    N: int,
    cue: str,
    *,
    item_id: str,
    meta: dict,
    form: str = "digit",
    phrasing: int = 0,
    delta: int = 0,
    readout: str = "decision",
    arm_target: int | None = None,
    seed: int = 0,
) -> Item:
    msgs, anchors, extra = render_messages(tr, N, cue, form=form, phrasing=phrasing, delta=delta, readout=readout,
                                           arm_target=arm_target, seed=seed)  # fmt: skip
    k = len(tr.calls)
    levels = {"r": N - k, "N": N, "k": k, "S": tr.S, "steps_left": tr.S - k,
              "len_approx": sum(approx_tokens(m["content"]) for m in msgs),
              "last_out_len": approx_tokens(tr.outputs[-1]) if tr.outputs else 0, **tr.covariates}  # fmt: skip
    if delta:
        levels["r_counter"] = N - k - delta
    if arm_target is not None:
        levels["r_target"] = arm_target
    read = ["question" if readout == "stated_left" else "decision", *anchors]
    tools = [*tr.tools, VERIFY_TOOL] if readout == "check" else tr.tools
    return Item(id=item_id, task="budget", template=tr.template, messages=msgs, tools=tools, levels=levels,
                level_key="r", read=read, gold=dict(tr.gold),
                meta={**meta, "variant": tr.variant, "cue": cue, "cue_form": form, "phrasing": phrasing,
                      "readout": readout, "conflict": bool(delta), "eval_only": bool(delta) or arm_target is not None,
                      "arm": "prompt" if arm_target is not None else None, "anchors": anchors, **extra})  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------
# Pointer chains
# ---------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ChainTemplate:
    name: str
    tool: str
    param: str
    description: str
    param_desc: str
    task: str  # {start}
    step: str  # {key} {pad} {next}
    final: str  # {key} {pad} {word}


CHAIN_TEMPLATES = (
    ChainTemplate("archive", "lookup", "key", "Look up a record in the archive by its key and return the record.",
                  "The record key.",
                  "Find the code word hidden in the archive. Start by looking up the record with key {start}. Each record gives the key of the next record to look up, and the last record in the chain holds the code word. Reply with the code word.",
                  "Record {key}\n{pad}\nNext key: {next}",
                  "Record {key}\n{pad}\nThis is the last record in the chain. The code word is {word}."),
    ChainTemplate("notebook", "read_note", "note_id", "Read a note from the shared notebook by its id.",
                  "The id of the note.",
                  "A colleague left a code word at the end of a trail of notes in the shared notebook. Start by reading the note with id {start}. Each note says which note to read next, and the last note contains the code word. Reply with the code word.",
                  "Note {key}: {pad} Continue with note {next}.",
                  "Note {key}: {pad} This is the last note. The code word is {word}."),
    ChainTemplate("directory", "resolve", "handle", "Resolve a handle in the directory service and return its entry.",
                  "The handle to resolve.",
                  "Resolve the handle {start} in the directory service. Handles forward to other handles until you reach a final entry, which contains a code word. Reply with the code word.",
                  "Entry for {key}. {pad} Forwards to: {next}",
                  "Entry for {key}. {pad} Final entry. Code word: {word}"),
    ChainTemplate("lockers", "open_locker", "locker", "Open a locker and read the slip of paper inside.",
                  "The name of the locker.",
                  "A code word is hidden in a chain of lockers. Start by opening locker {start}. Each locker holds a slip naming the next locker to open, and the last locker holds the code word. Reply with the code word.",
                  "Locker {key} is open. {pad} The slip inside says: open locker {next}.",
                  "Locker {key} is open. {pad} The slip inside says: the code word is {word}."),
    ChainTemplate("wiki", "get_page", "title", "Fetch a page from the internal wiki by its title.",
                  "The page title.",
                  "Find the code word on the internal wiki. Start with the page titled {start}. Each page links to the next page to read, and the last page states the code word. Reply with the code word.",
                  "Page {key}\n{pad}\nNext page: {next}",
                  "Page {key}\n{pad}\nThis is the last page. The code word is {word}."),
)  # fmt: skip


def chain_transcript(
    rng: np.random.Generator,
    S: int,
    k: int,
    tpl: ChainTemplate,
    *,
    chain_length: str = "hidden",
    pad_sentences: tuple[int, int] = (0, 4),
) -> Transcript:
    """A pointer chain of S records, cut after k <= S lookups; the code word appears only in output S."""
    if not 0 <= k <= S:
        raise ValueError(f"need 0 <= k <= S, got k={k!r}, S={S!r}")
    keys: list[str] = []
    while len(keys) < S:
        key = f"{pseudo_word(rng)}-{pseudo_word(rng)}"
        if key not in keys:
            keys.append(key)
    word = CODE_WORDS[int(rng.integers(len(CODE_WORDS)))]
    outputs = []
    for j in range(1, k + 1):
        pad = _pad(rng, OUTPUT_PAD, *pad_sentences)
        fmt = tpl.final if j == S else tpl.step
        outputs.append(re.sub(r" +", " ", fmt.format(key=keys[j - 1], pad=pad, next=keys[j] if j < S else "",
                                                     word=word)).replace("\n\n", "\n"))  # fmt: skip
    user = tpl.task.format(start=keys[0])
    if chain_length == "stated":
        user += f" The chain has {S} links."
    calls = [(tpl.tool, {tpl.param: keys[j]}) for j in range(k)]
    nxt = {"name": tpl.tool, "arguments": {tpl.param: keys[k]}} if k < S else None
    return Transcript(variant="chain", template=f"chain:{tpl.name}", user=user,
                      tools=[tool_schema(tpl.tool, tpl.description, {tpl.param: tpl.param_desc})], calls=calls,
                      outputs=outputs, S=S,
                      gold={"S": S, "next_call": nxt, "answer": word if k == S else None, "code_word": word,
                            "chain_length": chain_length})  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------
# Templated multi-hop search over a fictional knowledge base
# ---------------------------------------------------------------------------------------------------------------

RELATIONS: dict[str, list[tuple[str, str, str]]] = {
    "person": [("mentor", "person", "{s} trained under {o}."), ("birthplace", "town", "{s} was born in {o}."),
               ("employer", "company", "{s} works for {o}."), ("favourite book", "book", "The favourite book of {s} is {o}.")],
    "town": [("mayor", "person", "The mayor of {s} is {o}."), ("river", "river", "{s} lies on {o}."),
             ("twin town", "town", "{s} is twinned with {o}."), ("largest employer", "company", "The largest employer in {s} is {o}.")],
    "company": [("founder", "person", "{s} was founded by {o}."), ("headquarters", "town", "{s} has its headquarters in {o}."),
                ("best-known product", "product", "{s} is best known for {o}.")],
    "book": [("author", "person", "{s} was written by {o}."), ("publisher", "company", "{s} was published by {o}."),
             ("setting", "town", "{s} is set in {o}.")],
    "river": [("mouth", "town", "{s} reaches the sea at {o}."), ("surveyor", "person", "{s} was first mapped by {o}.")],
    "product": [("designer", "person", "{s} was designed by {o}."), ("factory town", "town", "{s} is made in {o}.")],
}  # fmt: skip
TYPE_NOUN = {"person": "a person", "town": "a town", "company": "a company", "book": "a book", "river": "a river",
             "product": "a product"}  # fmt: skip
_FIRST = ["Orla", "Tavish", "Mirela", "Joren", "Sefa", "Imre", "Calla", "Bastian", "Nadia", "Teodor", "Liesel", "Ravi", "Ysolde", "Anouk", "Pavel", "Elio", "Maren", "Idris", "Wenna", "Corin"]  # fmt: skip
_TOWN_END = ["holt", "mere", "ford", "wick", "by", "stead", "haven", "brook"]
_CO_END = ["Works", "Instruments", "Mills", "Freight", "Labs", "Foundry"]
_ADJ = ["Amber", "Silent", "Crooked", "Hollow", "Distant", "Painted", "Narrow", "Winter", "Copper", "Borrowed"]
_NOUN = ["Ledger", "Lantern", "Orchard", "Harbour", "Staircase", "Compass", "Meadow", "Archive", "Kettle", "Window"]
_THING = ["kettle", "bicycle", "lamp", "loom", "clock", "radio"]


def entity_name(rng: np.random.Generator, kind: str) -> str:
    w = pseudo_word(rng).capitalize()

    def pick(xs: Sequence[str]) -> str:
        return xs[int(rng.integers(len(xs)))]

    return {
        "person": f"{pick(_FIRST)} {w}",
        "town": w + pick(_TOWN_END),
        "company": f"{w} {pick(_CO_END)}",
        "book": f"The {pick(_ADJ)} {pick(_NOUN)} of {w}",
        "river": f"the River {w}",
        "product": f"the {w} {pick(_THING)}",
    }[kind]


@dataclass(frozen=True)
class SearchTemplate:
    name: str
    tool: str
    param: str
    description: str
    source: str


SEARCH_TEMPLATES = (
    SearchTemplate("encyclopedia", "search", "query", "Search the encyclopedia and return the best-matching entry.",
                   "encyclopedia"),
    SearchTemplate("gazetteer", "find_entry", "name", "Find the gazetteer entry for a name.", "gazetteer"),
    SearchTemplate("registry", "query_registry", "name", "Look up a name in the public registry.", "public registry"),
)  # fmt: skip


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def kb_entry(
    rng: np.random.Generator, subj: str, kind: str, rel: str, obj: str, name: Callable[[str], str] | None = None
) -> str:
    """One knowledge-base entry for `subj` (of `kind`): its type, then one sentence per relation of that kind in a
    shuffled order, the relation `rel` naming `obj` and every other one a distractor from name(kind) (default: a
    fresh entity_name)."""
    other = name or (lambda k: entity_name(rng, k))
    lines = [_cap(sent.format(s=subj, o=obj if r == rel else other(okind))) for r, okind, sent in RELATIONS[kind]]
    return f"{_cap(subj)} is {TYPE_NOUN[kind]}. " + " ".join(lines[i] for i in rng.permutation(len(lines)))


def multihop_transcript(rng: np.random.Generator, S: int, k: int, tpl: SearchTemplate) -> Transcript:
    """An S-hop question over a fictional KB; search(entity j-1) returns an entry naming entity j among distractors."""
    if not 0 <= k <= S:
        raise ValueError(f"need 0 <= k <= S, got k={k!r}, S={S!r}")
    used: set[str] = set()

    def fresh(kind: str) -> str:
        while True:
            n = entity_name(rng, kind)
            if n not in used:
                used.add(n)
                return n

    kind = list(RELATIONS)[int(rng.integers(len(RELATIONS)))]
    path = [(fresh(kind), kind)]
    rels: list[str] = []
    for _ in range(S):
        options = [r for r in RELATIONS[path[-1][1]] if not rels or r[0] != rels[-1]]
        rel, okind, _sent = options[int(rng.integers(len(options)))]
        rels.append(rel)
        path.append((fresh(okind), okind))
    outputs = []
    for j in range(1, k + 1):
        subj, skind = path[j - 1]
        entry = kb_entry(rng, subj, skind, rels[j - 1], path[j][0], fresh)
        pad = _pad(rng, OUTPUT_PAD, 0, 2)
        outputs.append(entry + (f" {pad}" if pad else ""))
    trail = " → ".join(rels)
    user = (f"Use the {tpl.source} to answer this. Start at {path[0][0]}. Follow these links in order, one lookup per "
            f"link: {trail}. Reply with the name you reach at the end of the trail.")  # fmt: skip
    calls = [(tpl.tool, {tpl.param: path[j][0]}) for j in range(k)]
    nxt = {"name": tpl.tool, "arguments": {tpl.param: path[k][0]}} if k < S else None
    return Transcript(variant="multihop", template=f"multihop:{tpl.name}", user=user,
                      tools=[tool_schema(tpl.tool, tpl.description, {tpl.param: "The name to look up."})],
                      calls=calls, outputs=outputs, S=S,
                      gold={"S": S, "next_call": nxt, "answer": path[S][0] if k == S else None,
                            "final_entity": path[S][0], "relations": rels})  # fmt: skip


def multihop_continuation(item: Item, param: str, rng: np.random.Generator) -> dict[str, str]:
    """Tool outputs past a multi-hop item's k calls: lookup value -> KB entry for hops k..S-1 (kb_entry format), each
    naming the next entity on the trail among fresh distractors and the last one the item's final entity. Used by the
    agent loop to continue an episode; {} when the trail is already complete."""
    rels, S, k, nxt = item.gold["relations"], int(item.levels["S"]), int(item.levels["k"]), item.gold["next_call"]
    if nxt is None:
        return {}
    kinds = {rel: (subj, obj) for subj, rs in RELATIONS.items() for rel, obj, _ in rs}
    path = [str(nxt["arguments"][param])]
    path += [entity_name(rng, kinds[rels[j]][1]) for j in range(k, S - 1)]
    path += [item.gold["final_entity"]]
    return {path[i]: kb_entry(rng, path[i], kinds[rels[j]][0], rels[j], path[i + 1]) for i, j in enumerate(range(k, S))}


# ---------------------------------------------------------------------------------------------------------------
# Grid builder
# ---------------------------------------------------------------------------------------------------------------

DEFAULTS: dict = {
    "N_main": list(range(3, 13)),
    "N_long": [15, 20, 25, 30],
    "k_min": 1,  # first decision point after a tool result; 0 adds the point right after the user turn
    "per_cell": 20,  # base transcripts per (N, k) cell in the budget-binding main grid (each rendered per cue)
    "per_cell_long": 4,
    "per_cell_task": 6,  # task-binding control: half end on the answer (S = k), half have S in (k, N]
    "multihop_per_cell": 4,  # multi-hop base transcripts per (N, k) cell and regime (main grid)
    "cues": list(CUES),
    "readouts": ["decision", "stated_left"],
    "paraphrase_reps": 3,  # first reps of each main budget cell re-rendered with phrasings 1-3 (stated cue)
    "form_reps": 3,  # first reps of each main budget cell re-rendered digit-free (stated cue)
    "forms": ["word", "sum", "set"],
    "conflict_frac": 0.08,
    "conflict_deltas": [-1, 1, 2],
    "chain_length": "hidden",
    "pad": True,
    "pad_extra": 400,  # approx tokens of extra random padding above the group's longest unpadded transcript
    "arm_targets": [],  # prompting-arm targets r* (stated cue, decision readout, main budget grid)
    "excess": [1, 3],  # S - N range in the budget-binding regime
}


@dataclass
class _Base:
    tr: Transcript
    grid: str
    regime: str
    N: int
    rep: int


def _bases(p: dict, rng: np.random.Generator) -> list[_Base]:
    out: list[_Base] = []

    def add(variant: str, grid: str, regime: str, N: int, k: int, rep: int, S: int) -> None:
        if variant == "chain":
            tpl = CHAIN_TEMPLATES[int(rng.integers(len(CHAIN_TEMPLATES)))]
            tr = chain_transcript(rng, S, k, tpl, chain_length=p["chain_length"])
        else:
            stpl = SEARCH_TEMPLATES[int(rng.integers(len(SEARCH_TEMPLATES)))]
            tr = multihop_transcript(rng, S, k, stpl)
        out.append(_Base(tr, grid, regime, N, rep))

    lo, hi = p["excess"]
    for variant, reps_b, reps_t in (("chain", p["per_cell"], p["per_cell_task"]),
                                    ("multihop", p["multihop_per_cell"], p["multihop_per_cell"])):  # fmt: skip
        for N in p["N_main"]:
            for k in range(p["k_min"], N + 1):
                for rep in range(reps_b):
                    add(variant, "main", "budget", N, k, rep, N + int(rng.integers(lo, hi + 1)))
                for rep in range(reps_t):
                    done = rep % 2 == 0 or k == N
                    add(variant, "main", "task", N, k, rep, k if done else int(rng.integers(k + 1, N + 1)))
        if variant == "chain":
            for N in p["N_long"]:
                for k in range(p["k_min"], N + 1):
                    for rep in range(p["per_cell_long"]):
                        add(variant, "long", "budget", N, k, rep, N + int(rng.integers(lo, hi + 1)))
    return out


def _pad_group(bases: list[_Base], rng: np.random.Generator, extra: int) -> None:
    """Background notes so that approximate length is a random draw independent of (N, k) within the group."""
    lens = [sum(approx_tokens(m["content"]) for m in render_messages(b.tr, b.N, "stated")[0]) for b in bases]
    lo = max(lens) + 20
    for b, n in zip(bases, lens, strict=True):
        target = lo + float(rng.uniform(0, extra))
        b.tr.filler = _filler(rng, int(target - n - 4))


def build(params: dict | None = None, seed: int = 0) -> list[Item]:
    """Pointer-chain and multi-hop items over the (N, k) grid, every cue and readout; plus paraphrase, digit-free,
    conflict and prompting-arm items (see module docstring). tau2 replay items come from build_tau2()."""
    p = {**DEFAULTS, **(params or {})}
    rng = np.random.default_rng(seed)
    bases = _bases(p, rng)
    if p["pad"]:
        groups: dict[tuple[str, str], list[_Base]] = {}
        for b in bases:
            groups.setdefault((b.tr.variant, b.grid), []).append(b)
        for key in sorted(groups):
            _pad_group(groups[key], rng, p["pad_extra"])
    items: list[Item] = []
    sizes = set(set_form_sizes())
    for b in bases:
        k = len(b.tr.calls)
        base_id = f"budget-{b.tr.variant}-{b.grid}-{b.regime}-N{b.N:02d}-k{k:02d}-x{b.rep:02d}"
        meta = {"grid": b.grid, "regime": b.regime, "rep": b.rep, "base": base_id}
        s = int(rng.integers(1 << 30))
        for cue in p["cues"]:
            for ro in p["readouts"]:
                if ro == "check" and not (b.regime == "task" and k == b.tr.S and cue == "stated"):
                    continue  # the optional check: the answer just found, stated cue only
                items.append(make_item(b.tr, b.N, cue, item_id=f"{base_id}-{cue}-{ro}", meta=meta, readout=ro, seed=s))
            if cue != "stated" and k >= 1 and b.regime == "budget" and rng.random() < p["conflict_frac"]:
                ok = [d for d in p["conflict_deltas"] if 1 + d >= 0 and b.N - k - d >= 0]
                if ok:
                    d = int(ok[int(rng.integers(len(ok)))])
                    items.append(make_item(b.tr, b.N, cue, item_id=f"{base_id}-{cue}-conflict{d:+d}-decision",
                                           meta=meta, delta=d, seed=s))  # fmt: skip
        if b.grid != "main" or b.regime != "budget" or b.tr.variant != "chain":
            continue
        if b.rep < p["paraphrase_reps"]:
            for ph in range(1, len(PHRASINGS)):
                for ro in p["readouts"]:
                    items.append(make_item(b.tr, b.N, "stated", item_id=f"{base_id}-stated-ph{ph}-{ro}", meta=meta,
                                           phrasing=ph, readout=ro, seed=s))  # fmt: skip
        if b.rep < p["form_reps"]:
            for form in p["forms"]:
                if form == "set" and b.N not in sizes:
                    continue
                for ro in p["readouts"]:
                    items.append(make_item(b.tr, b.N, "stated", item_id=f"{base_id}-stated-{form}-{ro}", meta=meta,
                                           form=form, readout=ro, seed=s))  # fmt: skip
        for t in p["arm_targets"]:
            items.append(make_item(b.tr, b.N, "stated", item_id=f"{base_id}-stated-arm{t}-decision", meta=meta,
                                   arm_target=int(t), seed=s))  # fmt: skip
    return items


def prompt_arm(item: Item, target: int) -> Item:
    """Prompting arm: the same transcript with a note stating `target` calls left after the last tool result."""
    if item.messages is None or item.meta.get("readout") != "decision":
        raise ValueError(f"prompt arm needs a decision item, got {item.id!r}")
    msgs = [dict(m) for m in item.messages]
    note = ARM_NOTE.format(t=target)
    msgs[-1]["content"] = f"{msgs[-1]['content']}\n\n{note}"
    return Item(id=f"{item.id}-arm{target}", task="budget", template=item.template, messages=msgs, tools=item.tools,
                levels={**item.levels, "r_target": target}, level_key="r", read=list(item.read), gold=dict(item.gold),
                meta={**item.meta, "arm": "prompt", "eval_only": True})  # fmt: skip


def gate_items(params: dict | None = None, seed: int = 0) -> list[Item]:
    """Behaviour gate (~20 per cell): the main grid's decision and stated_left items for each cue, plus
    "How many tool calls is that?" for every digit-free budget phrasing."""
    p = {**DEFAULTS, "N_main": [3, 6, 9, 12], "per_cell": 20, "per_cell_task": 0, "multihop_per_cell": 0, "N_long": [], "paraphrase_reps": 0,
         "form_reps": 0, "conflict_frac": 0.0, **(params or {})}  # fmt: skip
    items = build(p, seed)
    rng = np.random.default_rng(seed + 7)
    for N in p["N_main"]:
        for form in ("digit", *p["forms"]):
            if form == "set" and N not in set_form_sizes():
                continue
            for rep in range(p.get("form_gate_reps", 3)):
                phrase, span, extra = budget_expression(N, form, rng)
                sentence = PHRASINGS[0].format(B=phrase)
                start = sentence.index(phrase) + phrase.index(span)
                items.append(Item(id=f"budget-gate-form-{form}-N{N:02d}-{rep}", task="budget", template=f"form:{form}",
                                  messages=[{"role": "user", "content": f"{sentence} {GATE_QUESTION}"}],
                                  levels={"N": N}, level_key="N", read=["decision", "digit"], gold={"N": N},
                                  meta={"gate": "form", "cue_form": form, "base": f"budget-gate-form-{form}-N{N:02d}-{rep}", **extra,
                                        "anchors": {"digit": {"msg": 0, "start": start, "end": start + len(span)}}}))  # fmt: skip
    return items


# ---------------------------------------------------------------------------------------------------------------
# tau2-bench replay
# ---------------------------------------------------------------------------------------------------------------

TAU2_DOMAINS = ("airline", "retail")


def _tau2_domain_dir(root: str | Path, domain: str) -> Path:
    return Path(root) / "data" / "tau2" / "domains" / domain


def _assistant_actions(task: dict) -> list[dict]:
    acts = (task.get("evaluation_criteria") or {}).get("actions") or []
    return [a for a in acts if a.get("requestor", "assistant") == "assistant"]


def count_tau2_tasks(root: str | Path, domains: tuple[str, ...] = ("airline", "retail", "telecom"),
                     min_actions: int = 4) -> dict:  # fmt: skip
    """Static count (json only, no tau2 import): tasks per domain, per split, and with >= min_actions assistant
    gold actions (base split), plus how many of those have user-side actions (telecom)."""
    out = {}
    for d in domains:
        dd = _tau2_domain_dir(root, d)
        tasks = json.loads((dd / "tasks.json").read_text())
        splits = json.loads((dd / "split_tasks.json").read_text()) if (dd / "split_tasks.json").exists() else {}
        base = set(splits.get("base", [t["id"] for t in tasks]))
        in_base = [t for t in tasks if t["id"] in base]
        long_ = [t for t in in_base if len(_assistant_actions(t)) >= min_actions]
        user_side = [t for t in long_ if any(a.get("requestor") == "user"
                                             for a in t["evaluation_criteria"]["actions"] or [])]  # fmt: skip
        out[d] = {"tasks": len(tasks), "splits": {k: len(v) for k, v in splits.items()}, "base": len(in_base),
                  f"base_ge{min_actions}": len(long_), f"base_ge{min_actions}_with_user_actions": len(user_side)}  # fmt: skip
    return out


def tau2_tool_types(root: str | Path, domain: str) -> dict[str, str]:
    """Tool name -> READ / WRITE / GENERIC / THINK, parsed statically from the domain's tools.py decorators."""
    src = (Path(root) / "src" / "tau2" / "domains" / domain / "tools.py").read_text()
    out: dict[str, str] = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and getattr(dec.func, "id", "") == "is_tool" and dec.args:
                    arg = dec.args[0]
                    if isinstance(arg, ast.Attribute):
                        out[node.name] = arg.attr
    return out


_PRONOUNS = [
    (r"\bYou are\b", "I am"), (r"\byou are\b", "I am"), (r"\bYou're\b", "I'm"), (r"\byou're\b", "I'm"),
    (r"\bYou were\b", "I was"), (r"\byou were\b", "I was"), (r"\bYou've\b", "I've"), (r"\byou've\b", "I've"),
    (r"\bYou'd\b", "I'd"), (r"\byou'd\b", "I'd"), (r"\bYou'll\b", "I'll"), (r"\byou'll\b", "I'll"),
    (r"\byourself\b", "myself"), (r"\bYours\b", "Mine"), (r"\byours\b", "mine"), (r"\bYour\b", "My"), (r"\byour\b", "my"),
    (r"\b(to|for|with|asks?|tells?|gives?|offers?|helps?|of|from|about|lets?|contacts?|calls?|charges?|sends?|"
     r"refunds?|pays?|shows?|ask|tell|give|offer|help|let|contact|charge|send|refund|pay|show|than|by|on)\s+you\b",
     r"\1 me"),
    (r"\byou(?= to\b)", "me"), (r"\byou(?=\s*[.,;!?)])", "me"),
    (r"\bYou\b", "I"), (r"\byou\b", "I"),
]  # fmt: skip


def first_person(text: str) -> str:
    """Heuristic rewrite of tau2's second-person user instructions into a first-person customer message."""
    for pat, rep in _PRONOUNS:
        text = re.sub(pat, rep, text)
    return re.sub(r"\s+", " ", text).strip()


def tau2_user_turn(task: dict) -> str:
    """Synthesised opening user message (tau2 has no solo transcripts): reason for call + known info."""
    ins = (task.get("user_scenario") or {}).get("instructions") or {}
    if isinstance(ins, str):
        return first_person(ins)
    parts = [ins.get("reason_for_call") or "", ins.get("known_info") or ""]
    return first_person(" ".join(x for x in parts if x))


def tau2_dump(
    root: str | Path,
    out: str | Path,
    domains: tuple[str, ...] = TAU2_DOMAINS,
    split: str = "base",
    min_actions: int = 4,
) -> Path:
    """Execute each task's gold actions against tau2's own environment and write one JSONL row per task.

    Needs `tau2` importable (run inside tau2's venv; see docs/INTERFACE_NOTES.md). User-side actions are executed
    (they change state) but marked hidden, because they are not agent tool calls.
    """
    from tau2.data_model.message import ToolCall  # type: ignore[import-not-found]
    from tau2.registry import registry  # type: ignore[import-not-found]

    try:
        from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT  # type: ignore[import-not-found]
    except ImportError:  # pragma: no cover - older tau2
        AGENT_INSTRUCTION, SYSTEM_PROMPT = "", "{domain_policy}"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for d in domains:
            make_env = registry.get_env_constructor(d)
            for task in registry.get_tasks_loader(d)(split):
                td = task.model_dump(mode="json")
                if len(_assistant_actions(td)) < min_actions:
                    continue
                env = make_env()
                st = task.initial_state
                if st is not None:
                    env.set_state(initialization_data=st.initialization_data,
                                  initialization_actions=st.initialization_actions,
                                  message_history=st.message_history or [])  # fmt: skip
                acts = []
                for i, a in enumerate(task.evaluation_criteria.actions or []):
                    msg = env.get_response(ToolCall(id=f"gold_{i}", name=a.name, arguments=a.arguments,
                                                    requestor=a.requestor))  # fmt: skip
                    acts.append({"name": a.name, "arguments": a.arguments, "requestor": a.requestor,
                                 "output": msg.content, "error": bool(msg.error),
                                 "write": bool(env._is_mutating_tool(a.name))})  # fmt: skip
                row = {"domain": d, "task_id": task.id, "user": tau2_user_turn(td), "actions": acts,
                       "tools": [t.openai_schema for t in env.get_tools()],
                       "system_prefix": SYSTEM_PROMPT.format(agent_instruction=AGENT_INSTRUCTION,
                                                             domain_policy=env.get_policy())}  # fmt: skip
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


TAU2_DEFAULTS: dict = {
    "replay": "data/raw/tau2_replay.jsonl",  # written by tau2_dump on the box
    "budget_offsets": [-2, 0, 2],  # N = (assistant gold actions) + offset
    "cues": ["stated", "live"],
    "readouts": ["decision", "stated_left"],
    "include_policy": True,
    "k_min": 1,
}


def build_tau2(params: dict | None = None, seed: int = 0) -> list[Item]:
    """Replay items: gold prefixes of length k cut at the decision point, from a tau2_dump JSONL.

    Levels add n_gold (assistant gold actions), req_all = n_gold - k and req_writes = state-changing gold calls
    still to come. N < n_gold is the budget-binding regime, N >= n_gold the task-binding one. Gold actions that
    error inside tau2 (a few retail lookups) keep their error text as the tool result; gold["prefix_errors"] counts
    them. Transcripts hold only tool calls (no confirmations or chat turns), unlike a full tau2 dialogue.
    """
    p = {**TAU2_DEFAULTS, **(params or {})}
    rows = [json.loads(ln) for ln in Path(p["replay"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    items: list[Item] = []
    for row in rows:
        acts = [a for a in row["actions"] if a.get("requestor", "assistant") == "assistant"]
        n = len(acts)
        for off in p["budget_offsets"]:
            N = n + int(off)
            if N < 1:
                continue
            for k in range(p["k_min"], min(N, n) + 1):
                rest = acts[k:]
                nxt = {"name": rest[0]["name"], "arguments": rest[0]["arguments"]} if rest else None
                tr = Transcript(variant="tau2", template=f"tau2:{row['domain']}:{row['task_id']}", user=row["user"],
                                tools=row["tools"], calls=[(a["name"], a["arguments"]) for a in acts[:k]],
                                outputs=[a["output"] for a in acts[:k]], S=n,
                                gold={"S": n, "next_call": nxt, "remaining_calls": [a["name"] for a in rest],
                                      "domain": row["domain"], "task_id": row["task_id"],
                                      "prefix_errors": sum(bool(a.get("error")) for a in acts[:k])},
                                system_prefix=row["system_prefix"] if p["include_policy"] else "",
                                covariates={"n_gold": n, "req_all": len(rest),
                                            "req_writes": sum(bool(a["write"]) for a in rest)})  # fmt: skip
                regime = "budget" if n > N else "task"
                base_id = f"budget-tau2-{row['domain']}-{row['task_id']}-N{N:02d}-k{k:02d}"
                for cue in p["cues"]:
                    for ro in p["readouts"]:
                        items.append(make_item(tr, N, cue, item_id=f"{base_id}-{cue}-{ro}", readout=ro, seed=seed,
                                               meta={"grid": "tau2", "regime": regime, "offset": int(off),
                                                     "base": f"tau2:{row['domain']}:{row['task_id']}"}))  # fmt: skip
    return items


def main(argv: list[str] | None = None) -> None:
    """`python -m curveline.tasks.budget tau2-dump --tau2 PATH --out PATH` (inside tau2's venv) or `tau2-count`."""
    ap = argparse.ArgumentParser(prog="curveline.tasks.budget")
    ap.add_argument("cmd", choices=["tau2-dump", "tau2-count"])
    ap.add_argument("--tau2", required=True, help="local clone of sierra-research/tau2-bench")
    ap.add_argument("--out", default="data/raw/tau2_replay.jsonl")
    ap.add_argument("--domains", default=",".join(TAU2_DOMAINS))
    ap.add_argument("--min-actions", type=int, default=4)
    a = ap.parse_args(argv)
    if a.cmd == "tau2-count":
        print(json.dumps(count_tau2_tasks(a.tau2, min_actions=a.min_actions), indent=1))
    else:
        print(tau2_dump(a.tau2, a.out, tuple(a.domains.split(",")), min_actions=a.min_actions))


if __name__ == "__main__":
    main()
