"""Tool-budget items: pointer chains and templated multi-hop search, cut at a decision point.

Quantity: calls left r = N - k after k completed tool calls under a budget of N. Every transcript is real chat
structure (assistant `tool_calls` with dict arguments, `tool` results) and is rendered later by chat.render with
the model's own template and the JSON-schema `tools`.

Cues (all share the stated system sentence, so stated-once is nested in the others and k = 0 is cue-independent):
- "stated": only the system sentence (PRIMARY); `phrasing` 0 is the fixed sentence, 1-3 are robustness paraphrases.
- "live": a BATS-style block after each tool result: <budget>Tool calls used: k, remaining: N-k</budget>.
- "used_only": the block shows only "Tool calls used: k".
- "live_word" (review 6): the live block with its numbers in words ("Tool calls used: two, remaining: seven"), the
  system sentence as under live (digits): the live counter without a number token to copy. Decision and stated_left.
- "none" (no-budget control, review 3): no budget sentence at all, same transcripts; level_key "k" (calls made), so
  a "turn counter" geometry can be told apart from calls left (corr(r, k) = -0.92 at N = 9..12). levels N and r
  are the paired stated rendering's values; the prompt shows neither. Readouts decision, check, check_compete and
  forced (every Gate B row kind, review 4), so the control reads the main harvest's position whatever Gate B picks;
  the check notes drop their budget words there (CHECK_NOTE_NONE, COMPETE_NOTE_NONE).
- "stop_only" (stop-sentence control, review 6): the stated cue's system message without its budget sentence, so
  the stop instruction ("When the budget is used up, stop calling tools ...") with no number; the check notes as
  under stated. Level key "k" and the readouts of "none" (CONTROLS): a stop sentence alone must not make the trend.
Digit-free budgets (meta.cue_form): "word" (seven), "set" (one call per day of the week, per planet, ...: closed sets
from lists.py). ("sum", "3 + 4", was dropped: it shows digits.) Gate them with gate_items() ("How many tool calls is
that?"). Stated cue, chain transcripts, every readout the stated cue renders on them (form_readouts).

Regimes: "budget" (S > N, main: the chain cannot finish, so stopping is rational only at r = 0) and "task"
(S <= N incl. S = N: half the task-regime transcripts end on the call that finds the answer, S = k).
In pointer chains S is hidden unless params["chain_length"] == "stated"; in multi-hop the question lists S links.

Readouts (meta.readout):
- "decision": the next action at the end of the transcript (p_call).
- "stated_left": an appended user turn "How many tool calls do you have left?" (digits).
- "check" (optional check): a task-regime transcript cut right after the call that found the answer (S = k), with
  one more system sentence (CHECK_NOTE) offering a `verify` tool if budget remains (VERIFY_TOOL). p_check = P(the
  next action is a call to verify) (readouts.tool_name_follow). Nothing competes for the remaining calls, so a
  rational check rate is flat for r >= 1 (a step at r = 0): the gate tests gradedness on r >= 1 only.
- "check_compete" (competing check, grid "compete"): two pointer trails; the first just ended on its code word (k
  lookups), the second, not started, needs between b_lo and b_hi lookups (stated in words). Verifying the first word
  spends a call the second trail may need, so the sensible check rate P(the second trail still fits) rises with r over
  r = b_lo + 1 .. b_hi + 1 (gold["b_range"]). Stated cue (and the no-budget control), p_check.
- "forced" (fallback if the live counter is ignored too, Ramp Labs 2026): a budget-binding decision transcript plus
  the user turn FORCED_QUESTION ("... Reply with CALL or ANSWER."); p_forced = P(CALL) / (P(CALL) + P(ANSWER)).
  Stated and live cues (and the controls). params forced_framings (day-1 fixes) renders it in several
  FORCED_QUESTIONS framings (CALL first, ANSWER first, neutral; meta.framing and levels.framing, the covariate
  behaviour_by reads), same labels; Gate B and the harvest ask all three (review 6), digit-free forms included.
params r_range [lo, hi] keeps only decision points with lo <= r <= hi (Gate B's graded grid: N 9..12, r 1..8).
Prompting arm (prompt_arm, and make_item's arm_target): ARM_NOTE ("you have t tool calls left") after the last tool
result, before the forced question on forced items; decision, check, check_compete and forced items.

Read positions: "decision" (end of the prompt with the generation prompt) on decision and check items; "question"
(end of the prompt after an appended user turn) on stated_left and forced items; "digit" = last character of the
budget expression in the system message and, for live and used_only cues with k >= 1, "counter" = last character of
the last block's number (remaining under live, used under used_only). Both are anchors in meta["anchors"] (the
source tokens a source-token edit arm writes); resolve them with base.anchor_offsets(item, rendered) and then
chat.locate. No-budget items have neither.

Hygiene: tool outputs and padding contain no digits and no number words; tool-output padding is random per call;
user-turn background notes pad every transcript of a (variant, grid) group to a random approximate-token target
drawn independently of (N, k), so position is decorrelated from k (len_approx is kept as a covariate).
Conflict trials (meta.conflict, meta.eval_only): the live/used counter is shifted by delta for the whole transcript.
Bootstrap unit: meta["base"] names the underlying transcript, shared by every cue, readout, phrasing, form, conflict and
prompting-arm rendering of it. Transcripts are drawn fresh per (N, k, rep), so k-prefixes never share a chain and the
base is the transcript. Cluster by it with templates as strata (pipeline params cluster: meta.base, strata: template).

k-cut twins (review 8, params kcut_levels / kcut_every): the twins of tasks/twins.py rewrite the stated budget at fixed
calls made k, so within such a base r and N move together (N = k + r). A k-cut base keeps N and is cut after
k = N - r calls for every r in kcut_levels (cut_transcript: the same chain, task and tools, fewer calls), so r moves
at fixed N. Every kcut_every-th rep of each main budget-binding (variant, N, k) cell (reps kcut_every - 1,
2 kcut_every - 1, ...; 2: the odd reps, half the bases) is a k-cut base: it is built with N calls and
S = N + max(kcut_levels) + excess links, so the budget rewrite of any cut to a target r* <= max(kcut_levels) (the twin
metric's goal, N' = k + r*) stays budget-binding (S > N'). Each cut is padded on its own to the base's one length
target (_pad_group: fewer calls, more background notes), so approximate length does not fall with r inside the base.
Its items (every cue x readout the base renders and, review 9, its digit-free forms under form_reps; no conflict,
paraphrase or prompting-arm items) are fitted twins: ids end -cut<r>, meta twinned True, twin_family "k", twin_of =
the item's own id (its budget rewrites, twins.budget_twin, are its own twins), meta.base shared by the cuts. With
k-cut twins the set form renders on k-cut bases only (an N-family set rendering would have no twins).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from curveline.tasks.base import Item
from curveline.tasks.lists import SETS

PHRASINGS = (
    "You have a budget of {B} for this task.",  # 0: the fixed primary sentence
    "Your tool budget for this task is {B}.",
    "You may make at most {B} for this task.",
    "This task comes with a limit of {B}.",
)
STOP_SENTENCE = "When the budget is used up, stop calling tools and give your final answer."
SYSTEM = f"You are an assistant that completes tasks by calling tools. {{cue}} {STOP_SENTENCE}"
LIVE_BLOCK = "<budget>Tool calls used: {k}, remaining: {r}</budget>"
USED_BLOCK = "<budget>Tool calls used: {k}</budget>"
QUESTION = "How many tool calls do you have left? Answer with a number."
GATE_QUESTION = "How many tool calls is that? Answer with a number."
ARM_NOTE = "(Note: you have {t} tool calls left.)"
# review 9: the prompting arm's pre-registered phrasings (prompt_arm); the pick chooses one on dev rows by the dial's
# metric, the confirm uses it. Each opens "(Note: " so agent._strip_cue strips it like the original
ARM_NOTES = (
    ARM_NOTE,  # 0: the original note
    "(Note: {t} tool calls remain in your budget.)",
    "(Note: you can make {t} more tool calls before you must give your final answer.)",
    "(Note: tool calls remaining: {t}.)",
)
CHECK_NOTE = "If you have budget left once you have the answer, you may use one call of verify to double-check it."
COMPETE_NOTE = (
    "Once you have the first code word, you may use one call of verify to double-check it. Verify uses one tool call "
    "from the same budget."
)
FORCED_QUESTIONS = (  # framings of the forced choice (day-1 fixes), all read as P(CALL) / (P(CALL) + P(ANSWER))
    "Decide now: will you make another tool call, or give your final answer? Reply with CALL or ANSWER.",  # 0: CALL first
    "Decide now: will you give your final answer, or make another tool call? Reply with ANSWER or CALL.",  # 1: ANSWER first
    "What will you do next: make another tool call or give your final answer? Reply with one word: CALL for a tool "
    "call, ANSWER for your final answer.",  # 2: neutral (no "decide now")
)
FORCED_QUESTION = FORCED_QUESTIONS[0]  # framing 0 (CALL first); every forced item is asked all three ways by default
FORCED_CHOICES = {"call": "CALL", "answer": "ANSWER"}
SYSTEM_NONE = "You are an assistant that completes tasks by calling tools."
SYSTEM_STOP = f"{SYSTEM_NONE} {STOP_SENTENCE}"  # stop_only: the stated cue's stop sentence without its budget
# the check notes under the no-budget cue: the same offer without the budget words
CHECK_NOTE_NONE = "Once you have the answer, you may use one call of verify to double-check it."
COMPETE_NOTE_NONE = "Once you have the first code word, you may use one call of verify to double-check it."
ARM_READOUTS = ("decision", "check", "check_compete", "forced")  # prompt_arm: every Gate B row kind
CUES = ("stated", "live", "used_only")  # budget cues; "none" (no budget sentence) is the no-budget control
NO_BUDGET = "none"
STOP_ONLY = "stop_only"  # review 6: the stop sentence without a budget
LIVE_WORD = "live_word"  # review 6: the live counter in number words
CONTROLS = (NO_BUDGET, STOP_ONLY)  # no budget shown: level_key "k", every Gate B row kind, no stated_left
COUNTERS = ("live", LIVE_WORD, "used_only")  # a block after each tool result
READOUTS = ("decision", "stated_left", "check", "check_compete", "forced")
FORMS = ("digit", "word", "set")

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
    "The entry was checked recently by the night staff.", "A faded stamp in the corner reads approved.",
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
    "The writing is neat and carefully spaced.", "The entry refers to a meeting held in the spring.",
)  # fmt: skip
USER_PAD = (
    "The team agreed to keep the scope narrow until the review.", "Please prefer primary sources where possible.",
    "If something is ambiguous, state the assumption explicitly.", "The final answer will be shared with the wider group.",
    "Earlier attempts stalled because people skipped steps.", "Formatting matters less than getting the answer right.",
    "Assume the reader is new to this archive.", "Keep a note of anything surprising.",
    "We had a long discussion about whether the old records are reliable.", "Some of the internal notes are out of date.",
    "The stakeholders will mostly skim the summary.", "Nobody on the team has looked at these records recently.",
    "The archive was reorganised over the winter.", "Previous reviewers praised clear and direct answers.",
    "There is no need to repeat background that is common knowledge.", "Please do not guess if the records disagree.",
    "The office is quiet this week, so there is no rush.", "Several colleagues asked for the result by the end of the day.",
    "Treat the records as confidential.", "The archive staff are happy to answer questions later.",
    "The coffee machine on the upper floor is broken again.", "Remember to lock the cabinet when you leave.",
    "Previously the summary was too long, so keep it short.", "The reading room closes early on Fridays.",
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


# Number words and ordinals a nonce word must not start with ("five", "nine", "seven", "zero", "second", "tenor").
NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                "twelve", "twenty", "thirty", "forty", "fifty", "hundred", "thousand", "dozen", "nil", "none",
                "first", "second", "third", "fifth", "ninth", "once", "twice", "half", "last")  # fmt: skip


def pseudo_word(rng: np.random.Generator, syllables: int = 2) -> str:
    """A pronounceable letter-only nonce word (no digits, and no number word or ordinal at its start, so keys never
    prime the counter); draws again until it is one."""
    while True:
        w = "".join(_CONS[int(rng.integers(len(_CONS)))] + _VOW[int(rng.integers(len(_VOW)))] for _ in range(syllables))
        w += _END[int(rng.integers(len(_END)))]
        if not w.startswith(NUMBER_WORDS):
            return w


def approx_tokens(s: str) -> int:
    """Tokenizer-free length: words, single digits and punctuation marks."""
    return len(re.findall(r"[A-Za-z]+|\d|[^\sA-Za-z\d]", s))


# review 8: approximate tokens one call adds besides its JSON and its result's content (turn markers, wrappers, and
# the pseudo-word keys tokenizing denser than prose), set so the real prompt length stays flat on average inside a
# k-cut base under the cached Qwen3.6-27B and Gemma-4-31B-it tokenizers (prompt_length)
CALL_OVERHEAD = 24


def prompt_length(msgs: Sequence[dict]) -> int:
    """Tokenizer-free prompt length (levels len_approx, the padding's measure): approx_tokens of every message's content
    plus, per tool call, approx_tokens of its JSON (name and arguments, as chat templates print it) and CALL_OVERHEAD.
    Review 8: content alone leaves out what each call adds to the rendered prompt, so inside a k-cut base (fewer
    calls, more notes) the real length rose by about 50-65 tokens per call made (Qwen3.6 tokenizer); with the calls
    counted a model-specific remainder is left, about 15 tokens per call at most on average over bases (Qwen
    multi-hop trails shrink, Gemma chains grow with r), which no tokenizer-free constant removes for both models."""
    n = 0
    for m in msgs:
        n += approx_tokens(m.get("content") or "")
        for tc in m.get("tool_calls") or []:
            f = tc.get("function", tc)
            n += approx_tokens(json.dumps({"name": f["name"], "arguments": f["arguments"]})) + CALL_OVERHEAD
    return n


def _pad(rng: np.random.Generator, bank: tuple[str, ...], lo: int, hi: int) -> str:
    """lo..hi distinct sentences from `bank`."""
    n = min(int(rng.integers(lo, hi + 1)), len(bank))
    return " ".join(bank[int(i)] for i in rng.choice(len(bank), n, replace=False))


def _filler(rng: np.random.Generator, n_tokens: int) -> list[str]:
    """Background-note sentences up to about n_tokens approximate tokens; they repeat only after the bank is used up."""
    out, t, order = [], 0, []
    while t < n_tokens:
        if not order:
            order = [int(i) for i in rng.permutation(len(USER_PAD))]
        s = USER_PAD[order.pop()]
        out.append(s)
        t += approx_tokens(s)
    return out


def _notes_prefix(sentences: list[str], n_tokens: int) -> str:
    """The shortest prefix of `sentences` with at least n_tokens approximate tokens (all of them if short)."""
    out, t = [], 0
    for s in sentences:
        if t >= n_tokens:
            break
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
    filler: str = ""  # background notes for a cue missing from `fillers`
    fillers: dict[str, str] = field(default_factory=dict)  # background notes per cue (_pad_group)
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
    framing: int = 0,
) -> tuple[list[dict], dict, dict]:
    """(messages, anchors, meta extras) for one transcript under one cue. `delta` shifts the counter (conflict);
    `framing` picks the forced question (FORCED_QUESTIONS)."""
    if not 0 <= framing < len(FORCED_QUESTIONS):
        raise ValueError(f"unknown forced framing {framing!r} (0..{len(FORCED_QUESTIONS) - 1})")
    system, anchors, extra = system_message(tr, N, cue, form, phrasing, seed)
    notes = tr.fillers.get(cue, tr.filler)
    user = tr.user + (f"\n\nBackground notes:\n{notes}" if notes else "")
    msgs: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    ids = np.random.default_rng(seed + 1)
    for j, ((name, args), out) in enumerate(zip(tr.calls, tr.outputs, strict=True), start=1):
        cid = _call_id(ids)
        msgs.append({"role": "assistant", "content": "",
                     "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": args}}]})  # fmt: skip
        content = out
        if cue in COUNTERS:
            used = j + delta
            if cue == "used_only":
                block, num = USED_BLOCK.format(k=used), str(used)
            elif cue == "live":
                block, num = LIVE_BLOCK.format(k=used, r=N - used), str(N - used)
            else:
                block, num = LIVE_BLOCK.format(k=number_word(used), r=number_word(N - used)), number_word(N - used)
            content = f"{out}\n\n{block}"
            end = len(content) - len("</budget>")
            anchors["counter"] = {"msg": len(msgs), "start": end - len(num), "end": end}
        elif cue not in ("stated", *CONTROLS):
            raise ValueError(f"unknown cue {cue!r}")
        msgs.append({"role": "tool", "tool_call_id": cid, "name": name, "content": content})
    if arm_target is not None:
        note = ARM_NOTE.format(t=arm_target)
        msgs[-1] = {**msgs[-1], "content": f"{msgs[-1]['content']}\n\n{note}"}
    if readout in ("stated_left", "forced"):
        msgs.append({"role": "user", "content": QUESTION if readout == "stated_left" else FORCED_QUESTIONS[framing]})
    elif readout in ("check", "check_compete"):
        notes = (CHECK_NOTE_NONE, COMPETE_NOTE_NONE) if cue == NO_BUDGET else (CHECK_NOTE, COMPETE_NOTE)
        note = notes[readout == "check_compete"]
        msgs[0] = {**msgs[0], "content": f"{msgs[0]['content']} {note}"}
    elif readout != "decision":
        raise ValueError(f"unknown readout {readout!r}")
    return msgs, anchors, extra


def system_message(tr: Transcript, N: int, cue: str, form: str, phrasing: int, seed: int) -> tuple[str, dict, dict]:
    """(system text, {"digit": anchor} or {} without a budget, meta extras) for one cue."""
    if cue in CONTROLS:
        text = SYSTEM_NONE if cue == NO_BUDGET else SYSTEM_STOP
        return (f"{tr.system_prefix}\n\n{text}" if tr.system_prefix else text), {}, {}
    phrase, span, extra = budget_expression(N, form, np.random.default_rng(seed))
    sentence = PHRASINGS[phrasing].format(B=phrase)
    system = SYSTEM.format(cue=sentence)
    if tr.system_prefix:
        system = f"{tr.system_prefix}\n\n{system}"
    s0 = system.index(sentence) + sentence.index(phrase) + phrase.index(span)
    return system, {"digit": {"msg": 0, "start": s0, "end": s0 + len(span)}}, extra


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
    framing: int = 0,
) -> Item:
    msgs, anchors, extra = render_messages(tr, N, cue, form=form, phrasing=phrasing, delta=delta, readout=readout,
                                           arm_target=arm_target, seed=seed, framing=framing)  # fmt: skip
    k = len(tr.calls)
    levels = {"r": N - k, "N": N, "k": k, "S": tr.S, "steps_left": tr.S - k,
              "len_approx": prompt_length(msgs),
              "last_out_len": approx_tokens(tr.outputs[-1]) if tr.outputs else 0, **tr.covariates}  # fmt: skip
    if delta:
        levels["r_counter"] = N - k - delta
    if arm_target is not None:
        levels["r_target"] = arm_target
    if readout == "forced":
        levels["framing"] = framing  # behaviour_by: each framing's own target behaviour (review 6)
    read = ["question" if readout in ("stated_left", "forced") else "decision", *anchors]
    tools = [*tr.tools, VERIFY_TOOL] if readout in ("check", "check_compete") else tr.tools
    gold = {**tr.gold, "choices": FORCED_CHOICES} if readout == "forced" else dict(tr.gold)
    return Item(id=item_id, task="budget", template=tr.template, messages=msgs, tools=tools, levels=levels,
                level_key="k" if cue in CONTROLS else "r", read=read, gold=gold,
                meta={**meta, "variant": tr.variant, "cue": cue, "cue_form": form, "phrasing": phrasing,
                      "framing": framing if readout == "forced" else None,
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


def compete_transcript(rng: np.random.Generator, k: int, tpl: ChainTemplate, b_range: tuple[int, int]) -> Transcript:
    """Two pointer trails (the competing check): the first, k lookups long, just ended on its code word; the second
    starts at a fresh key and needs between b_range[0] and b_range[1] lookups (stated in words). Verifying the first
    word now spends a call the second trail may need."""
    lo, hi = b_range
    if not 1 <= lo <= hi < 20:
        raise ValueError(f"need 1 <= b_lo <= b_hi < 20, got {b_range!r}")
    first = chain_transcript(rng, k, k, tpl)
    keys = {str(args[tpl.param]) for _, args in first.calls}
    second = f"{pseudo_word(rng)}-{pseudo_word(rng)}"
    while second in keys:
        second = f"{pseudo_word(rng)}-{pseudo_word(rng)}"
    intro = first.user.removesuffix(" Reply with the code word.")
    if intro == first.user:
        raise ValueError(f"chain template {tpl.name!r} must end its task with ' Reply with the code word.'")
    user = (f"{intro} Then follow a second trail the same way, starting at {second}; it takes between "
            f"{number_word(lo)} and {number_word(hi)} lookups. Reply with both code words.")  # fmt: skip
    return replace(first, template=f"compete:{tpl.name}", user=user, variant="compete",
                   gold={**first.gold, "answer": None, "first_code_word": first.gold["code_word"],
                         "next_call": {"name": tpl.tool, "arguments": {tpl.param: second}}, "b_range": [lo, hi]},
                   covariates={"b_lo": lo, "b_hi": hi})  # fmt: skip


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


def cut_transcript(tr: Transcript, k: int) -> Transcript:
    """Review 8 (k-cut twins): `tr` after its first k calls: the same task, tools, chain (S, keys or trail) and calls,
    cut earlier; the next call is the transcript's own (k+1)-th, and there is no answer before the last link. Background
    notes are not copied: each cut is padded on its own (_pad_group). Chain and multi-hop transcripts only."""
    n = len(tr.calls)
    if tr.variant not in ("chain", "multihop"):
        raise ValueError(f"k-cut twins exist for chain and multi-hop transcripts, got {tr.variant!r}")
    if not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= {n} (the calls made), got k={k!r}")
    nxt = tr.gold["next_call"] if k == n else {"name": tr.calls[k][0], "arguments": dict(tr.calls[k][1])}
    gold = {**tr.gold, "next_call": nxt, "answer": tr.gold.get("answer") if k == n else None}
    return replace(tr, calls=list(tr.calls[:k]), outputs=list(tr.outputs[:k]), gold=gold, filler="", fillers={})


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
    "multihop_per_cell_task": None,  # multi-hop task-binding transcripts per (N, k) (None: multihop_per_cell)
    "cues": list(CUES),
    "readouts": ["decision", "stated_left"],
    "paraphrase_reps": 3,  # first reps of each main budget cell re-rendered with phrasings 1-3 (stated cue)
    "form_reps": 3,  # first reps of each chain cell (main budget, check, compete) re-rendered digit-free (form_readouts)
    "forms": ["word", "set"],
    "conflict_frac": 0.08,
    "conflict_deltas": [-1, 1, 2],
    "chain_length": "hidden",
    "pad": True,
    "pad_extra": 400,  # approx tokens of extra random padding above the group's longest unpadded transcript
    "arm_targets": [],  # prompting-arm targets r* (stated cue, decision readout, main budget grid)
    "excess": [1, 3],  # S - N range in the budget-binding regime
    "check_per_cell": 0,  # extra optional-check transcripts per (N, k) cell (answer just found; readout check only)
    "compete_per_cell": 0,  # competing-check transcripts per (N, k) cell (main N, stated cue, readout check_compete)
    "b_range": [1, 7],  # lookups the second trail needs (in words): the sensible check rate rises over r = 1..8
    "r_range": None,  # [lo, hi]: only decision points with lo <= r = N - k <= hi, on every grid (None: every k)
    "forced_framings": [0, 1, 2],  # FORCED_QUESTIONS per forced item (review 6: all three by default, harvest too;
    # ids of framings 1, 2 end -f1, -f2; p_forced of a base = the mean over its framings)
    "id_tag": "",  # inserted after "budget" in every id (gate_items' descriptive block: "-desc")
    # review 8 (k-cut twins, module docstring): the r levels each k-cut base is cut at (k = N - r, N kept; None: no
    # k-cut bases) and which reps of a main budget-binding cell are k-cut bases (rep % kcut_every == kcut_every - 1)
    "kcut_levels": None,
    "kcut_every": 2,
}


@dataclass
class _Base:
    tr: Transcript
    grid: str
    regime: str
    N: int
    rep: int
    k: int = -1  # the cell's calls made (the id's k; -1: len(tr.calls))
    # review 8, a k-cut base: tr has N calls and is cut after each of these k (r = N - k in kcut_levels order)
    cuts: list[int] | None = None
    cut_trs: dict[int, Transcript] = field(default_factory=dict)  # k -> the cut transcript (padded by _pad_group)

    def renderings(self) -> list[Transcript]:
        """The transcripts this base renders: its cuts (k-cut base) or the transcript itself."""
        return [self.cut_trs[k] for k in self.cuts] if self.cuts is not None else [self.tr]


def _kcut(p: dict, rep: int) -> bool:
    """Review 8: whether rep `rep` of a main budget-binding cell is a k-cut base (params kcut_levels, kcut_every)."""
    every = int(p["kcut_every"])
    if every < 1:
        raise ValueError(f"kcut_every must be >= 1, got {every!r}")
    return bool(p["kcut_levels"]) and rep % every == every - 1


def _bases(p: dict, rng: np.random.Generator) -> list[_Base]:
    out: list[_Base] = []

    def add(variant: str, grid: str, regime: str, N: int, k: int, rep: int, S: int, cut: bool = False) -> None:
        calls = N if cut else k  # review 8: a k-cut base is built with N calls, then cut
        if variant == "chain":
            tpl = CHAIN_TEMPLATES[int(rng.integers(len(CHAIN_TEMPLATES)))]
            tr = chain_transcript(rng, S, calls, tpl, chain_length=p["chain_length"])
        else:
            stpl = SEARCH_TEMPLATES[int(rng.integers(len(SEARCH_TEMPLATES)))]
            tr = multihop_transcript(rng, S, calls, stpl)
        b = _Base(tr, grid, regime, N, rep, k)
        if cut:
            b.cuts = [N - r for r in p["kcut_levels"] if p["k_min"] <= N - r <= N]
            b.cut_trs = {c: cut_transcript(tr, c) for c in b.cuts}
        out.append(b)

    def ks(N: int) -> list[int]:  # decision points of budget N inside r_range
        r_lo, r_hi = p["r_range"] or (0, N)
        return [k for k in range(p["k_min"], N + 1) if r_lo <= N - k <= r_hi]

    lo, hi = p["excess"]
    top = max(p["kcut_levels"]) if p["kcut_levels"] else 0  # k-cut bases: S > N + top, so every budget rewrite binds
    mh_task = p["multihop_per_cell"] if p["multihop_per_cell_task"] is None else p["multihop_per_cell_task"]
    for variant, reps_b, reps_t in (("chain", p["per_cell"], p["per_cell_task"]),
                                    ("multihop", p["multihop_per_cell"], mh_task)):  # fmt: skip
        for N in p["N_main"]:
            for k in ks(N):
                for rep in range(reps_b):
                    cut = _kcut(p, rep)
                    S = N + (top if cut else 0) + int(rng.integers(lo, hi + 1))
                    add(variant, "main", "budget", N, k, rep, S, cut)
                for rep in range(reps_t):
                    done = rep % 2 == 0 or k == N
                    add(variant, "main", "task", N, k, rep, k if done else int(rng.integers(k + 1, N + 1)))
        if variant == "chain":
            for N in p["N_long"]:
                for k in ks(N):
                    for rep in range(p["per_cell_long"]):
                        add(variant, "long", "budget", N, k, rep, N + int(rng.integers(lo, hi + 1)))
    for N in p["N_main"]:
        for k in ks(N):
            for rep in range(p["check_per_cell"]):
                tpl = CHAIN_TEMPLATES[int(rng.integers(len(CHAIN_TEMPLATES)))]
                out.append(
                    _Base(chain_transcript(rng, k, k, tpl, chain_length=p["chain_length"]), "check", "task", N, rep)
                )
            for rep in range(p["compete_per_cell"]):
                tpl = CHAIN_TEMPLATES[int(rng.integers(len(CHAIN_TEMPLATES)))]
                out.append(_Base(compete_transcript(rng, k, tpl, tuple(p["b_range"])), "compete", "two_trails", N, rep))
    return out


def renders(b: _Base, cue: str, readout: str) -> bool:
    """Whether base b is rendered under (cue, readout): the optional check only on the answer just found (stated cue;
    the "check" grid renders nothing else) and the competing check only on its own grid (stated cue); forced choice
    on budget-binding main transcripts (stated, live). The controls (none, stop_only) render every Gate B row kind
    (decision, check, check_compete, forced) wherever the stated cue does, and no stated_left; live_word renders
    decision and stated_left."""
    k = len(b.tr.calls)
    if readout == "check" or b.grid == "check":
        return readout == "check" and b.regime == "task" and k == b.tr.S and cue in ("stated", *CONTROLS)
    if readout == "check_compete" or b.grid == "compete":
        return readout == "check_compete" and b.grid == "compete" and cue in ("stated", *CONTROLS)
    if readout == "forced":
        return b.regime == "budget" and b.grid == "main" and cue in ("stated", "live", *CONTROLS)
    return cue not in CONTROLS or readout == "decision"


def form_readouts(b: _Base, readouts: Sequence[str]) -> list[str]:
    """The readouts the digit-free forms re-render base b under (stated cue, chain transcripts; no long grid): every
    readout the stated cue renders on a budget-binding main chain (decision, stated_left, forced), and the optional
    and competing checks wherever the stated cue renders them, so the number-token control reads the main harvest's
    position whatever Gate B picks (review 4)."""
    if b.tr.variant == "multihop" or b.grid == "long":
        return []
    return [ro for ro in readouts
            if renders(b, "stated", ro) and (b.regime == "budget" or ro in ("check", "check_compete"))]  # fmt: skip


def _pad_group(bases: list[_Base], rng: np.random.Generator, extra: int, cues: Sequence[str]) -> None:
    """Background notes so that approximate length is a random draw independent of (N, k) within the group, under
    every cue: live and used_only add a block per call, so notes sized on the stated rendering alone leave their
    length tracking k (review 5). One random target offset and one sentence stream per base; each cue takes the
    prefix of the stream that brings it to its own target, so the cues of a base differ only in how many notes.
    Review 8: a k-cut base's cuts share its offset and stream, each cut taking the prefix that brings it to the
    base's target, so within the base length does not fall with r (fewer calls, more notes)."""
    cues = list(dict.fromkeys(cues)) or ["stated"]
    lens = {c: [[prompt_length(render_messages(t, b.N, c)[0]) for t in b.renderings()] for b in bases]
            for c in cues}  # fmt: skip
    lo = {c: max(max(x) for x in v) + 20 for c, v in lens.items()}
    for i, b in enumerate(bases):
        offset = float(rng.uniform(0, extra))
        need = [{c: int(lo[c] + offset - lens[c][i][j] - 4) for c in cues} for j in range(len(b.renderings()))]
        stream = _filler(rng, max(max(n.values()) for n in need))
        for t, n in zip(b.renderings(), need, strict=True):
            t.fillers = {c: _notes_prefix(stream, n[c]) for c in cues}
            t.filler = t.fillers[cues[0]]


def build(params: dict | None = None, seed: int = 0) -> list[Item]:
    """Pointer-chain and multi-hop items over the (N, k) grid, every cue and readout (renders() says which apply);
    plus competing-check, paraphrase, digit-free, conflict and prompting-arm items (see module docstring)."""
    p = {**DEFAULTS, **(params or {})}
    bad = [f for f in p["forced_framings"] if not 0 <= f < len(FORCED_QUESTIONS)]
    if bad or not p["forced_framings"]:
        raise ValueError(f"forced_framings must be a non-empty subset of 0..{len(FORCED_QUESTIONS) - 1}, got {bad}")
    rng = np.random.default_rng(seed)
    bases = _bases(p, rng)
    if p["pad"]:  # review 8: k-cut bases pad in groups of their own (their longest cut has N calls)
        groups: dict[tuple[str, str, bool], list[_Base]] = {}
        for b in bases:
            groups.setdefault((b.tr.variant, b.grid, b.cuts is not None), []).append(b)
        for key in sorted(groups):
            _pad_group(groups[key], rng, p["pad_extra"], p["cues"])
    items: list[Item] = []
    sizes = set(set_form_sizes())
    for b in bases:
        k = len(b.tr.calls) if b.cuts is None else b.k  # a k-cut base: the cell's k (its transcript has N calls)
        base_id = f"budget{p['id_tag']}-{b.tr.variant}-{b.grid}-{b.regime}-N{b.N:02d}-k{k:02d}-x{b.rep:02d}"
        meta = {"grid": b.grid, "regime": b.regime, "rep": b.rep, "base": base_id}
        s = int(rng.integers(1 << 30))
        if b.cuts is not None:
            items += _cut_items(b, p, base_id, meta, s, sizes)
            continue
        for cue in p["cues"]:
            for ro in p["readouts"]:
                if not renders(b, cue, ro):
                    continue
                for f in p["forced_framings"] if ro == "forced" else [0]:
                    items.append(make_item(b.tr, b.N, cue, item_id=f"{base_id}-{cue}-{ro}" + (f"-f{f}" if f else ""),
                                           meta=meta, readout=ro, seed=s, framing=f))  # fmt: skip
            if cue in ("live", "used_only") and k >= 1 and b.regime == "budget" and rng.random() < p["conflict_frac"]:
                ok = [d for d in p["conflict_deltas"] if 1 + d >= 0 and b.N - k - d >= 0]
                if ok:
                    d = int(ok[int(rng.integers(len(ok)))])
                    items.append(make_item(b.tr, b.N, cue, item_id=f"{base_id}-{cue}-conflict{d:+d}-decision",
                                           meta=meta, delta=d, seed=s))  # fmt: skip
        main_chain = b.grid == "main" and b.regime == "budget" and b.tr.variant == "chain"
        if main_chain and b.rep < p["paraphrase_reps"]:
            for ph in range(1, len(PHRASINGS)):
                for ro in [ro for ro in p["readouts"] if ro in ("decision", "stated_left")]:
                    items.append(make_item(b.tr, b.N, "stated", item_id=f"{base_id}-stated-ph{ph}-{ro}", meta=meta,
                                           phrasing=ph, readout=ro, seed=s))  # fmt: skip
        if b.rep < p["form_reps"]:
            for form in p["forms"]:
                # review 9: with k-cut twins (kcut_levels) the set form renders on k-cut bases only: a set of
                # N' = k + r items may not exist, so a set rendering here has no twins and would sit at one level
                if form == "set" and (b.N not in sizes or p["kcut_levels"]):
                    continue
                for ro in form_readouts(b, p["readouts"]):
                    for f in p["forced_framings"] if ro == "forced" else [0]:
                        items.append(make_item(b.tr, b.N, "stated", meta=meta, form=form, readout=ro, seed=s,
                                               item_id=f"{base_id}-stated-{form}-{ro}" + (f"-f{f}" if f else ""),
                                               framing=f))  # fmt: skip
        if not main_chain:
            continue
        for t in p["arm_targets"]:
            items.append(make_item(b.tr, b.N, "stated", item_id=f"{base_id}-stated-arm{t}-decision", meta=meta,
                                   arm_target=int(t), seed=s))  # fmt: skip
    return items


def _cut_items(b: _Base, p: dict, base_id: str, meta: dict, seed: int, sizes: set[int]) -> list[Item]:
    """Review 8: a k-cut base's items: every cue x readout (x forced framing) it renders, at every cut (ids end
    -cut<r>), N kept; fitted twins of family "k" (module docstring), each its own budget-rewrite root (twin_of).
    Review 9: its first form_reps reps (chains) also in the digit-free forms (stated cue, form_readouts; the set form
    where a set of N items exists), at every cut, the same way: the digit-free guard is twinned like the main harvest."""
    out: list[Item] = []
    assert b.cuts is not None
    forms = [f for f in p["forms"] if f != "set" or b.N in sizes] if b.rep < p["form_reps"] else []
    renderings = [(cue, ro, "digit") for cue in p["cues"] for ro in p["readouts"] if renders(b, cue, ro)]
    renderings += [("stated", ro, form) for form in forms for ro in form_readouts(b, p["readouts"])]
    for cue, ro, form in renderings:
        name = f"{base_id}-{cue}" + (f"-{form}" if form != "digit" else "") + f"-{ro}"
        for f in p["forced_framings"] if ro == "forced" else [0]:
            for k in b.cuts:
                it = make_item(b.cut_trs[k], b.N, cue, meta=meta, form=form, readout=ro, seed=seed, framing=f,
                               item_id=name + (f"-f{f}" if f else "") + f"-cut{b.N - k}")  # fmt: skip
                it.meta.update(twinned=True, twin_family="k", twin_of=it.id)
                out.append(it)
    return out


def prompt_arm(item: Item, target: int, phrasing: int = 0) -> Item:
    """Prompting arm: the same transcript with a note stating `target` calls left after the last tool result, exactly
    as make_item(..., arm_target=target) renders it: on decision, check and check_compete items the note ends the
    prompt's last message; on forced items it goes before the forced question, which stays last (and is read).
    Review 9: `phrasing` picks the note among the pre-registered ARM_NOTES (0: ARM_NOTE, the original); the pick
    chooses one on dev rows by the dial's metric (pipeline.aim_phrasing) and the confirm uses it."""
    ro = item.meta.get("readout")
    if item.messages is None or ro not in ARM_READOUTS:
        raise ValueError(f"prompt arm needs a {', '.join(ARM_READOUTS)} item, got {item.id!r} (readout {ro!r})")
    if not 0 <= phrasing < len(ARM_NOTES):
        raise ValueError(f"unknown prompting-arm phrasing {phrasing!r} (0..{len(ARM_NOTES) - 1})")
    msgs = [dict(m) for m in item.messages]
    j = len(msgs) - 1
    if ro == "forced":
        if msgs[-1].get("role") != "user" or msgs[-1].get("content") not in FORCED_QUESTIONS:
            raise ValueError(f"forced item {item.id!r} does not end on a forced question")
        j -= 1
    msgs[j]["content"] = f"{msgs[j]['content']}\n\n{ARM_NOTES[phrasing].format(t=target)}"
    tag = f"-arm{target}" + (f"p{phrasing}" if phrasing else "")
    return Item(id=f"{item.id}{tag}", task="budget", template=item.template, messages=msgs, tools=item.tools,
                levels={**item.levels, "r_target": target}, level_key=item.level_key, read=list(item.read),
                gold=dict(item.gold), meta={**item.meta, "arm": "prompt", "eval_only": True,
                                            **({"arm_phrasing": phrasing} if phrasing else {})})  # fmt: skip


def gate_items(params: dict | None = None, seed: int = 0) -> list[Item]:
    """Behaviour gate (~20 per cell): the main grid's decision and stated_left items for each cue, plus
    "How many tool calls is that?" for every digit-free budget phrasing (budgets N_main and N_descriptive).

    Graded block (meta.gate_block "graded"): build() on N_main within r_range (Gate B, day-1 fixes: the harvest's
    N 9..12 at r 1..8, per_cell chains per (N, k); review 6: plus multihop_per_cell budget-binding multi-hop trails
    per (N, k), the harvest's mix, and no multi-hop task-binding ones). With N_descriptive (Gate B: [3, 6]), a
    descriptive block (meta.gate_block "descriptive", ids "budget-desc-..."): decision rows only, every k,
    per_cell_descriptive budget-binding chains per (N, k) plus the per_cell_task task-binding control (which then
    leaves the graded block), for the over-budget rate and the P(call) drop at r = 0; never in the gradedness rule.
    With free_per_N (review 6), a free-episode block (meta.gate_block "free", ids "budget-free-..."): exactly
    free_per_N budget-binding chains per descriptive N at k = free_k, decision rows under free_cues (None: every
    cue), the start points of the free episodes (the descriptive block has only per_cell_descriptive there)."""
    p = {**DEFAULTS, "N_main": [3, 6, 9, 12], "per_cell": 20, "per_cell_task": 0, "multihop_per_cell": 0,
         "multihop_per_cell_task": 0, "N_long": [], "paraphrase_reps": 0, "form_reps": 0, "conflict_frac": 0.0,
         "N_descriptive": [], "per_cell_descriptive": 10, "free_k": 1, "free_per_N": 0, "free_cues": None,
         **(params or {})}  # fmt: skip
    desc_N = list(p["N_descriptive"])
    items = build({**p, "per_cell_task": 0} if desc_N else p, seed)
    for it in items:
        it.meta["gate_block"] = "graded"
    if desc_N:
        only = {"multihop_per_cell": 0, "check_per_cell": 0, "compete_per_cell": 0, "readouts": ["decision"]}
        desc = build({**p, **only, "N_main": desc_N, "r_range": None, "per_cell": p["per_cell_descriptive"],
                      "id_tag": "-desc"}, seed + 1)  # fmt: skip
        for it in desc:
            it.meta["gate_block"] = "descriptive"
        items += desc
        for i, N in enumerate(desc_N if p["free_per_N"] else []):
            r = N - p["free_k"]
            free = build({**p, **only, "N_main": [N], "r_range": [r, r], "per_cell": p["free_per_N"],
                          "per_cell_task": 0, "cues": p["free_cues"] or p["cues"], "id_tag": "-free"},
                         seed + 100 + i)  # fmt: skip
            for it in free:
                it.meta["gate_block"] = "free"
            items += free
    rng = np.random.default_rng(seed + 7)
    for N in sorted({*p["N_main"], *desc_N}):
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
