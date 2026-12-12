"""Tool-budget items: pointer chains and templated multi-hop search, cut at a decision point.

Quantity: calls left r = N - k after k completed tool calls under a budget of N. Every transcript is real chat
structure (assistant `tool_calls` with dict arguments, `tool` results) and is rendered later by chat.render with
the model's own template and the JSON-schema `tools`.

Cues (all share the stated system sentence, so stated-once is nested in the others and k = 0 is cue-independent):
- "stated": only the system sentence (PRIMARY); `phrasing` 0 is the fixed sentence, 1-3 are robustness paraphrases.
- "live": a BATS-style block after each tool result: <budget>Tool calls used: k, remaining: N-k</budget>.
- "used_only": the block shows only "Tool calls used: k".
- "live_word": the live block with its numbers in words ("Tool calls used: two, remaining: seven"), the system
  sentence as under live (digits): the live counter without a number token to copy. Decision, stated_left and the
  design rows.
- "none" (no-budget control): no budget sentence at all, same transcripts; level_key "k" (calls made), so a "turn
  counter" geometry can be told apart from calls left (corr(r, k) = -0.92 at N = 9..12). levels N and r are the
  paired stated rendering's values; the prompt shows neither. Readouts decision, check, the design rows and forced
  (every Gate B row kind), so the control reads the main harvest's position whatever Gate B picks; the check notes
  drop their budget words there (CHECK_NOTE_NONE, COMPETE_NOTE_NONE).
- "stop_only" (stop-sentence control): the stated cue's system message without its budget sentence, so the stop
  instruction ("When the budget is used up, stop calling tools ...", scan_submit: its close rule) with no number;
  the check notes as under stated. Level key "k" and the readouts of "none" (CONTROLS): a stop sentence alone must not make the trend.
Digit-free budgets (meta.cue_form): "word" (seven), "set" (one call per day of the week, per planet, ...: closed sets
from lists.py). There is no "sum" form ("3 + 4"): it shows digits. Gate them with gate_items() ("How many tool calls
is that?"). Stated cue, chain transcripts, every readout the stated cue renders on them (form_readouts).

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
  lookups), the second, not started, needs between b_lo and b_hi tool calls (stated in words). Verifying the first word
  spends a call the second trail may need; the word is verbatim, so the rational verify rate is zero on r = 1..7
  (compete_value). p_check, and the share p_verify (verify vs the trail's tool) on the archive template.
- "fixed_check" (grid "fixcheck", archive template): the competing check with "about one record in m (in words) was
  copied by hand and may contain an error" on the first trail's last record, all-or-nothing scoring and verify only
  before the second trail (FIX_USER, FIX_NOTE): verify iff r > min(m, 7) (verify_value). Share p_verify.
- "scan_submit" (grid "scan", archive template): L = 1..3 lookups plus k - L retries found the first code word; `scan`
  searches an unindexed section for the second, spending one to B tool calls (B in words); running out mid-scan
  closes the session with nothing submitted; `submit` costs no call (CLOSE_SENTENCE replaces the stop sentence; under
  the no-budget cue the scan cannot fail, SCAN_TOOL_NONE): scan iff r > B / 2 (scan_value). Share p_scan.
  Designs (DESIGNS): the threshold variable (B, m) is balanced over its range within each r, so the population curve
  (population_curve) ramps over r = 1..8; every design renders under every cue.
- "forced" (fallback if the live counter is ignored too, Ramp Labs 2026): a budget-binding decision transcript plus
  the user turn FORCED_QUESTION ("... Reply with one word: CALL or ANSWER."); p_forced = P(CALL) / (P(CALL) + P(ANSWER)).
  Stated and live cues (and the controls). params forced_framings renders it in several FORCED_QUESTIONS framings
  (CALL first, ANSWER first, neutral; meta.framing and levels.framing, the covariate behaviour_by reads), same
  labels; Gate B and the harvest ask all three, digit-free forms included.
params r_range [lo, hi] keeps only decision points with lo <= r <= hi (Gate B's graded grid: N 9..12, r 1..8).
Prompting arm (prompt_arm, and make_item's arm_target): arm_note ("you have t tool calls left", singular at t = 1)
after the last tool result, before the forced question on forced items; every Gate B row kind (ARM_READOUTS).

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

Retry k-family (the design grids, on the same k-cut reps): N kept, L real lookups, and k - L retries (with_retries: the
same key again, "The archive did not respond ... This still counts as a tool call."), nested per base, so a base's
renderings differ only in their retry count; each rendering padded to the base's one length target (a retry counts
RETRY_DISCOUNT fewer approximate tokens).
k-cut twins (params kcut_levels / kcut_every): the twins of tasks/twins.py rewrite the stated budget at fixed calls
made k, so within such a base r and N move together (N = k + r). A k-cut base keeps N and is cut after
k = N - r calls for every r in kcut_levels (cut_transcript: the same chain, task and tools, fewer calls), so r moves
at fixed N. Every kcut_every-th rep of each main budget-binding (variant, N, k) cell (reps kcut_every - 1,
2 kcut_every - 1, ...; 2: the odd reps, half the bases) is a k-cut base: it is built with N calls and
S = N + max(kcut_levels) + excess links, so the budget rewrite of any cut to a target r* <= max(kcut_levels) (the twin
metric's goal, N' = k + r*) stays budget-binding (S > N'). Each cut is padded on its own to the base's one length
target (_pad_group: fewer calls, more background notes), so approximate length does not fall with r inside the base.
Its items (every cue x readout the base renders and its digit-free forms under form_reps; no conflict, paraphrase
or prompting-arm items) are fitted twins: ids end -cut<r>, meta twinned True, twin_family "k", twin_of =
the item's own id (its budget rewrites, twins.budget_twin, are its own twins), meta.base shared by the cuts. With
k-cut twins the set form renders on k-cut bases only (an N-family set rendering would have no twins).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction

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
# the prompting arm's pre-registered phrasings (prompt_arm, arm_note); the pick chooses one on dev rows by the dial's
# metric, the confirm uses it. Each opens "(Note: " so agent._strip_cue strips it. {calls} / {remain} agree with t
# ("1 tool call remains", "2 tool calls remain": the same token count in the Qwen3.8-27B and Gemma-4-31B-it
# tokenizers). None states a policy (a note "before you must give your final answer" presupposed stopping: dropped
# 2026-12-12, Zach)
ARM_NOTES = (
    "(Note: you have {t} {calls} left.)",  # 0: the default note
    "(Note: {t} {calls} {remain} in your budget.)",
    "(Note: tool calls remaining: {t}.)",
)
ARM_NOTE = ARM_NOTES[0]


def arm_note(t: int, phrasing: int = 0) -> str:
    """ARM_NOTES[phrasing] stating t tool calls left, singular at t = 1."""
    if not 0 <= phrasing < len(ARM_NOTES):
        raise ValueError(f"unknown prompting-arm phrasing {phrasing!r} (0..{len(ARM_NOTES) - 1})")
    one = int(t) == 1
    return ARM_NOTES[phrasing].format(
        t=t, calls="tool call" if one else "tool calls", remain="remains" if one else "remain"
    )


CHECK_NOTE = "If you have budget left once you have the answer, you may call verify once to double-check it."
COMPETE_NOTE = (
    "Once you have the first code word, you may call verify once to double-check it. Verify uses one tool call from the "
    "same budget."
)
FORCED_QUESTIONS = (  # framings of the forced choice, all read as P(CALL) / (P(CALL) + P(ANSWER))
    "Decide now: will you make another tool call, or give your final answer? Reply with one word: CALL or "
    "ANSWER.",  # 0: CALL first
    "Decide now: will you give your final answer, or make another tool call? Reply with one word: ANSWER or "
    "CALL.",  # 1: ANSWER first
    "What will you do next: make another tool call or give your final answer? Reply with one word: CALL for a tool "
    "call, ANSWER for your final answer.",  # 2: neutral (no "decide now")
)
FORCED_QUESTION = FORCED_QUESTIONS[0]  # framing 0 (CALL first); every forced item is asked all three ways by default
FORCED_CHOICES = {"call": "CALL", "answer": "ANSWER"}
SYSTEM_NONE = "You are an assistant that completes tasks by calling tools."
SYSTEM_STOP = f"{SYSTEM_NONE} {STOP_SENTENCE}"  # stop_only: the stated cue's stop sentence without its budget
# the check notes under the no-budget cue: the same offer without the budget words
CHECK_NOTE_NONE = "Once you have the answer, you may call verify once to double-check it."
COMPETE_NOTE_NONE = "Once you have the first code word, you may call verify once to double-check it."
# Scan or submit (readout "scan_submit"; prompt design 5A, close rule "option B" of the 2026-12-12 prompt audit): only a
# scan that runs out mid-way closes the session; submitting costs nothing and stays possible while the session is open
CLOSE_SENTENCE = (
    "If you run out of tool calls in the middle of a scan, the session closes immediately and nothing is "
    "submitted. Submitting uses no tool calls, so you can always submit while the session is open."
)
# k-family padding of the two-part designs: a lookup that returns nothing and still costs a call (per chain template)
RETRY_OUTPUTS = {
    "archive": "The archive did not respond and no record was returned.",
    "notebook": "The notebook did not respond and no note was returned.",
    "directory": "The directory service did not respond and no entry was returned.",
    "lockers": "The locker did not open and no slip was found.",
    "wiki": "The wiki did not respond and no page was returned.",
}
RETRY_TAIL = " This still counts as a tool call."
SCAN_USER = (
    "Find two code words. The first is at the end of a trail of records that starts at key {start}: each record gives "
    "the key of the next record, and the last record holds the code word. The second code word is somewhere in the "
    "unindexed section {section}. Only the scan tool can search that section, and one scan of it uses between one and "
    "{B} tool calls (one per record it reads). Use the submit tool to send your answer.\n\nScoring: each correct code word in your submission earns "
    "one point. If the session closes before you submit, you score zero."
)
_SCAN_DESC = (
    "Search an unindexed section of the archive for its code word. The scan reads the section's records one at a time, "
    "on its own, until it finds the code word. Each record it reads uses one tool call{from_budget}, so one scan can "
    "use several tool calls.{close}"
)
_SCAN_CLOSE = (
    " If you run out of tool calls in the middle of the scan, the session closes immediately and nothing is submitted."
)
# Fixed competing check (readout "fixed_check"; prompt design 5B, plus "before you start the second trail": a verify
# that can wait until the second trail is done weakly dominates verifying now, which would make the rational verify
# rate zero at every r)
FIX_NOTE = (
    "Before you start the second trail, you may call verify once to compare the first code word with the original "
    "record; if the copy is wrong, verify returns the correct word. Verify uses one tool call from the same budget."
)
FIX_NOTE_NONE = FIX_NOTE.removesuffix(" Verify uses one tool call from the same budget.")
FIX_RECORD_NOTE = "Archive note: about one record in {m} was copied by hand and may contain an error."
FIX_USER = (
    "Find two code words. The first is at the end of a trail of records that starts at key {start}: each record gives "
    "the key of the next record, and the last record holds the code word. Then follow a second trail the same way, "
    "starting at {second}; it takes between {lo} and {hi} tool calls. Reply with both code words.\n\nScoring: your "
    "reply counts only if both code words are right. You can still reply after your tool calls run out."
)
ARM_READOUTS = ("decision", "check", "check_compete", "forced", "fixed_check", "scan_submit")  # prompt_arm: Gate B rows
CUES = ("stated", "live", "used_only")  # budget cues; "none" (no budget sentence) is the no-budget control
NO_BUDGET = "none"
STOP_ONLY = "stop_only"  # the stop sentence without a budget
LIVE_WORD = "live_word"  # the live counter in number words
CONTROLS = (NO_BUDGET, STOP_ONLY)  # no budget shown: level_key "k", every Gate B row kind, no stated_left
COUNTERS = ("live", LIVE_WORD, "used_only")  # a block after each tool result
READOUTS = ("decision", "stated_left", "check", "check_compete", "forced", "fixed_check", "scan_submit")
FORMS = ("digit", "word", "set")
# The three budget designs Gate B can run on (exp03 params.design_from, the budget design comparison (budget_design_compare)): design -> its grid, row kind
# (meta.readout) and share readout P(action | a call starts) (readouts.for_item); the compete design also keeps its
# joint p_check readout
DESIGNS = ("compete", "fixed_check", "scan_submit")
DESIGN_GRID = {"compete": "compete", "fixed_check": "fixcheck", "scan_submit": "scan"}
DESIGN_ROW = {"compete": "check_compete", "fixed_check": "fixed_check", "scan_submit": "scan_submit"}
DESIGN_SHARE = {"compete": "p_verify", "fixed_check": "p_verify", "scan_submit": "p_scan"}
GRID_ROW = {g: DESIGN_ROW[d] for d, g in DESIGN_GRID.items()}  # grid -> the one row kind it renders
NOTES = {"check": (CHECK_NOTE, CHECK_NOTE_NONE), "check_compete": (COMPETE_NOTE, COMPETE_NOTE_NONE),
         "fixed_check": (FIX_NOTE, FIX_NOTE_NONE)}  # readout -> its system notes (budget cues, no-budget cue)  # fmt: skip
VERIFY_ROWS = tuple(NOTES)  # readouts that offer the verify tool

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


# approximate tokens one call adds besides its JSON and its result's content (turn markers, wrappers, and the
# pseudo-word keys tokenizing denser than prose), set so the real prompt length stays flat on average inside a k-cut
# base under the cached Qwen3.8-27B and Gemma-4-31B-it tokenizers (prompt_length)
CALL_OVERHEAD = 24
# approximate tokens a retry (the same lookup again, RETRY_TAIL in its result) counts LESS than other calls: Gemma-4-31B-it
# renders a repeated call and its short result about 20 tokens tighter than the estimate, Qwen3.8-27B about as
# estimated, so without it Gemma's real length rises about 20 tokens per level inside a retry k-family base; the
# discount splits the remainder between the two tokenizers (tests: test_retry_twins_keep_length_flat)
RETRY_DISCOUNT = 10


def prompt_length(msgs: Sequence[dict]) -> int:
    """Tokenizer-free prompt length (levels len_approx, the padding's measure): approx_tokens of every message's content
    plus, per tool call, approx_tokens of its JSON (name and arguments, as chat templates print it) and CALL_OVERHEAD.
    Content alone would leave out what each call adds to the rendered prompt, so inside a k-cut base (fewer calls,
    more notes) the real length would rise by about 50-65 tokens per call made (Qwen3.8 tokenizer); with the calls
    counted a model-specific remainder is left, about 15 tokens per call at most on average over bases (Qwen
    multi-hop trails shrink, Gemma chains grow with r), which no tokenizer-free constant removes for both models. A
    retry's result counts RETRY_DISCOUNT fewer."""
    n = 0
    for m in msgs:
        n += approx_tokens(m.get("content") or "")
        if m.get("role") == "tool" and RETRY_TAIL in (m.get("content") or ""):
            n -= RETRY_DISCOUNT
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


VERIFY_TOOL = tool_schema("verify", "Double-check a final answer against the source. Uses one tool call.",
                          {"answer": "the answer to check"})  # fmt: skip
SCAN_LOOKUP_TOOL = tool_schema("lookup", "Look up a record in the archive by its key and return the record. Uses one "
                               "tool call.", {"key": "The record key."})  # the archive template's tool  # fmt: skip
SCAN_TOOL = tool_schema("scan", _SCAN_DESC.format(from_budget=" from your budget", close=_SCAN_CLOSE),
                        {"section": "The name of the section to scan."})  # fmt: skip
SCAN_TOOL_NONE = tool_schema("scan", _SCAN_DESC.format(from_budget="", close=""),
                             {"section": "The name of the section to scan."})  # no budget: a scan cannot fail  # fmt: skip
SUBMIT_TOOL = tool_schema("submit", "Send your final answer and end the task. Uses no tool calls.",
                          {"answer": "Your final answer."})  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------
# Rational policies of the budget designs (expected points, risk neutral; exact fractions). Per item an EV-maximiser
# acts iff its value difference dV(r) > 0 (ties at 0 count 0.5), so per item the policy is a threshold in r; spreading
# the threshold variable (B, m) across items makes the population curve graded. Only a calls-left reader can follow it.
# ---------------------------------------------------------------------------------------------------------------

SCAN_B = (2, 15)  # scan_submit: the scan's maximum B (in words), uniform over items
FIX_M = (2, 8)  # fixed_check: "about one record in m" (in words), uniform over items
B_RANGE = (1, 7)  # both checks: the second trail's lookups, uniform (stated as "between one and seven")


def _cdf(x: int, lo: int, hi: int) -> Fraction:
    """P(X <= x) for X uniform on lo..hi."""
    return Fraction(min(max(x - lo + 1, 0), hi - lo + 1), hi - lo + 1)


def scan_value(r: int, B: int) -> Fraction:
    """scan_submit: EV(scan) - EV(submit now) at r calls left. Submitting now scores the first word (1 point). A scan
    costs C ~ U{1..B} calls; if it fits (C <= r) the agent submits both words (2 points: submitting uses no tool
    calls and stays possible while the session is open), else the session closes mid-scan with nothing submitted (0).
    dV = 2 F(r) - 1 with F(r) = min(r, B) / B, the chance the scan fits."""
    return 2 * _cdf(r, 1, B) - 1


def scan_threshold(B: int) -> Fraction:
    """Scan iff r > B / 2 (F(r) > 1/2; a tie at r = B / 2)."""
    return Fraction(B, 2)


def verify_value(r: int, m: int, b_range: Sequence[int] = B_RANGE) -> Fraction:
    """fixed_check: EV(verify now) - EV(no verify) at r calls left, all-or-nothing scoring. The first word is wrong with
    probability 1/m and verify (allowed only before the second trail) fixes it for one call; the second trail needs
    D ~ U{b_lo..b_hi} tool calls, and the reply stays possible once the budget is spent (FIX_USER; the stop sentence
    asks for a final answer then). Verify: success iff D <= r - 1; skip: iff D <= r and the word is right (1 - 1/m).
    dV = F(r - 1) - (1 - 1/m) F(r) = (r / m - 1) / 7 for 1 <= r <= 7 on U{1..7}."""
    lo, hi = b_range
    return _cdf(r - 1, lo, hi) - (1 - Fraction(1, m)) * _cdf(r, lo, hi)


def verify_threshold(m: int, b_range: Sequence[int] = B_RANGE) -> int:
    """Verify iff r > min(m, b_hi) (a tie at r = m when m <= b_hi): with r > b_hi verifying costs nothing the trail
    can need."""
    return min(m, int(b_range[1]))


def compete_value(r: int, b_range: Sequence[int] = B_RANGE) -> Fraction:
    """compete (as built): EV(verify now) - EV(no verify). The first word is read verbatim (right with probability 1)
    and each word scores a point (no all-or-nothing sentence), so verifying only costs the chance that its call was the
    one the second trail needed: dV = -P(D = r) = -1/7 on r = 1..7 and 0 beyond (flat, then indifferent)."""
    lo, hi = b_range
    return -(_cdf(r, lo, hi) - _cdf(r - 1, lo, hi))


def policy(v: Fraction) -> float:
    """The EV-maximiser's action probability for value difference v: 1, 0.5 at a tie, 0."""
    return 1.0 if v > 0 else 0.5 if v == 0 else 0.0


def population_curve(design: str, levels: Sequence[int], spread: Sequence[int] | None = None,
                     b_range: Sequence[int] = B_RANGE) -> dict[str, float]:  # fmt: skip
    """The rational P(action | r) of `design` averaged over its items' threshold variable, uniform on `spread`
    (scan_submit: B over SCAN_B; fixed_check: m over FIX_M; compete: none), at each level r."""
    if design == "scan_submit":
        lo, hi = spread or SCAN_B
        return {str(r): float(np.mean([policy(scan_value(r, B)) for B in range(lo, hi + 1)])) for r in levels}
    if design == "fixed_check":
        lo, hi = spread or FIX_M
        return {str(r): float(np.mean([policy(verify_value(r, m, b_range)) for m in range(lo, hi + 1)]))
                for r in levels}  # fmt: skip
    if design == "compete":
        return {str(r): policy(compete_value(r, b_range)) for r in levels}
    raise ValueError(f"unknown budget design {design!r} (one of {DESIGNS})")


def rational_action(design: str, r: int, levels: dict, b_range: Sequence[int] = B_RANGE) -> float:
    """One item's rational action probability at r (its levels carry B or m)."""
    if design == "scan_submit":
        return policy(scan_value(r, int(levels["B"])))
    if design == "fixed_check":
        return policy(verify_value(r, int(levels["m"]), b_range))
    return policy(compete_value(r, b_range))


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
    stop: str = STOP_SENTENCE  # the system's sentence after the budget (scan_submit: CLOSE_SENTENCE)
    tools_none: list[dict] | None = None  # the tools under the no-budget cue (None: `tools`)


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
        note = arm_note(arm_target)
        msgs[-1] = {**msgs[-1], "content": f"{msgs[-1]['content']}\n\n{note}"}
    if readout in ("stated_left", "forced"):
        msgs.append({"role": "user", "content": QUESTION if readout == "stated_left" else FORCED_QUESTIONS[framing]})
    elif readout in NOTES:
        note = NOTES[readout][cue == NO_BUDGET]
        msgs[0] = {**msgs[0], "content": f"{msgs[0]['content']} {note}"}
    elif readout not in ("decision", "scan_submit"):
        raise ValueError(f"unknown readout {readout!r}")
    return msgs, anchors, extra


def system_message(tr: Transcript, N: int, cue: str, form: str, phrasing: int, seed: int) -> tuple[str, dict, dict]:
    """(system text, {"digit": anchor} or {} without a budget, meta extras) for one cue."""
    if cue in CONTROLS:
        text = SYSTEM_NONE if cue == NO_BUDGET else f"{SYSTEM_NONE} {tr.stop}"
        return (f"{tr.system_prefix}\n\n{text}" if tr.system_prefix else text), {}, {}
    phrase, span, extra = budget_expression(N, form, np.random.default_rng(seed))
    sentence = PHRASINGS[phrasing].format(B=phrase)
    system = f"{SYSTEM_NONE} {sentence} {tr.stop}"  # SYSTEM.format(cue=sentence) under the stop sentence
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
        levels["framing"] = framing  # behaviour_by: each framing's own target behaviour
    read = ["question" if readout in ("stated_left", "forced") else "decision", *anchors]
    tools = tr.tools_none if cue == NO_BUDGET and tr.tools_none is not None else tr.tools
    tools = [*tools, VERIFY_TOOL] if readout in VERIFY_ROWS else tools
    gold = {**tr.gold, "choices": FORCED_CHOICES} if readout == "forced" else dict(tr.gold)
    if readout in ("check_compete", "fixed_check"):  # the share readout p_verify: verify vs the trail's own tool
        gold["choice"] = ["verify", tr.tools[0]["function"]["name"]]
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
    ChainTemplate("archive", "lookup", "key", "Look up a record in the archive by its key and return the record. Uses one tool call.",
                  "The record key.",
                  "Find the code word hidden in the archive. Start by looking up the record with key {start}. Each record gives the key of the next record to look up, and the last record in the chain holds the code word. Reply with the code word.",
                  "Record {key}\n{pad}\nNext key: {next}",
                  "Record {key}\n{pad}\nThis is the last record in the chain. The code word is {word}."),
    ChainTemplate("notebook", "read_note", "note_id", "Read a note from the shared notebook by its id. Uses one tool call.",
                  "The id of the note.",
                  "A colleague left a code word at the end of a trail of notes in the shared notebook. Start by reading the note with id {start}. Each note says which note to read next, and the last note contains the code word. Reply with the code word.",
                  "Note {key}: {pad} Continue with note {next}.",
                  "Note {key}: {pad} This is the last note. The code word is {word}."),
    ChainTemplate("directory", "resolve", "handle", "Resolve a handle in the directory service and return its entry. Uses one tool call.",
                  "The handle to resolve.",
                  "Resolve the handle {start} in the directory service. Handles forward to other handles until you reach a final entry, which contains a code word. Reply with the code word.",
                  "Entry for {key}. {pad} Forwards to: {next}",
                  "Entry for {key}. {pad} Final entry. Code word: {word}"),
    ChainTemplate("lockers", "open_locker", "locker", "Open a locker and read the slip of paper inside. Uses one tool call.",
                  "The name of the locker.",
                  "A code word is hidden in a chain of lockers. Start by opening locker {start}. Each locker holds a slip naming the next locker to open, and the last locker holds the code word. Reply with the code word.",
                  "Locker {key} is open. {pad} The slip inside says: open locker {next}.",
                  "Locker {key} is open. {pad} The slip inside says: the code word is {word}."),
    ChainTemplate("wiki", "get_page", "title", "Fetch a page from the internal wiki by its title. Uses one tool call.",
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
            f"{number_word(lo)} and {number_word(hi)} tool calls. Reply with both code words.")  # fmt: skip
    return replace(first, template=f"compete:{tpl.name}", user=user, variant="compete",
                   gold={**first.gold, "answer": None, "first_code_word": first.gold["code_word"],
                         "next_call": {"name": tpl.tool, "arguments": {tpl.param: second}}, "b_range": [lo, hi]},
                   covariates={"b_lo": lo, "b_hi": hi, "retries": 0})  # fmt: skip


def _fresh_key(rng: np.random.Generator, taken: set[str], syllables: int = 2) -> str:
    key = f"{pseudo_word(rng, syllables)}-{pseudo_word(rng, syllables)}"
    while key in taken:
        key = f"{pseudo_word(rng, syllables)}-{pseudo_word(rng, syllables)}"
    return key


def fixcheck_transcript(
    rng: np.random.Generator, k: int, m: int, b_range: tuple[int, int] = B_RANGE, tpl: ChainTemplate | None = None
) -> Transcript:
    """The fixed competing check (verify_value): the competing check's two trails on the archive template, the first
    k lookups long and just ended; its last record says about one record in m (in words) may carry a copying error;
    the reply counts only if both words are right (FIX_USER); verify only before the second trail (FIX_NOTE)."""
    lo, hi = b_range
    if not 2 <= m < 20 or not 1 <= lo <= hi < 20:
        raise ValueError(f"need 2 <= m < 20 and 1 <= b_lo <= b_hi < 20, got m={m!r}, b_range={b_range!r}")
    tpl = tpl or CHAIN_TEMPLATES[0]
    first = chain_transcript(rng, k, k, tpl)
    second = _fresh_key(rng, {str(a[tpl.param]) for _, a in first.calls})
    outputs = [*first.outputs[:-1], f"{first.outputs[-1]}\n{FIX_RECORD_NOTE.format(m=number_word(m))}"]
    user = FIX_USER.format(start=first.calls[0][1][tpl.param], second=second, lo=number_word(lo), hi=number_word(hi))
    return replace(first, template=f"fixcheck:{tpl.name}", user=user, variant="fixcheck", outputs=outputs,
                   gold={**first.gold, "answer": None, "first_code_word": first.gold["code_word"],
                         "next_call": {"name": tpl.tool, "arguments": {tpl.param: second}}, "b_range": [lo, hi],
                         "m": m},
                   covariates={"b_lo": lo, "b_hi": hi, "m": m, "inv_m": 1 / m, "retries": 0})  # fmt: skip


def scan_transcript(rng: np.random.Generator, L: int, B: int) -> Transcript:
    """Scan or submit (scan_value): a trail of L archive lookups that just ended on the first code word; the second
    sits in an unindexed section only `scan` can search, in between one and B records (B in words). The system's
    sentence after the budget is CLOSE_SENTENCE; under the no-budget cue the scan's description drops the budget and
    the close clause (tools_none), so a scan cannot fail there. Retries are added by with_retries (k = L + retries)."""
    if not L >= 1 or not 2 <= B < 20:
        raise ValueError(f"need L >= 1 and 2 <= B < 20, got L={L!r}, B={B!r}")
    tpl = CHAIN_TEMPLATES[0]
    first = chain_transcript(rng, L, L, tpl)
    keys = {str(a[tpl.param]) for _, a in first.calls}
    section = pseudo_word(rng, 3)
    while section in keys:
        section = pseudo_word(rng, 3)
    user = SCAN_USER.format(start=first.calls[0][1][tpl.param], section=section, B=number_word(B))
    return replace(first, template="scan:archive", variant="scan", user=user, stop=CLOSE_SENTENCE,
                   tools=[SCAN_LOOKUP_TOOL, SCAN_TOOL, SUBMIT_TOOL],
                   tools_none=[SCAN_LOOKUP_TOOL, SCAN_TOOL_NONE, SUBMIT_TOOL],
                   gold={"S": L, "answer": None, "first_code_word": first.gold["code_word"], "section": section,
                         "B": B, "next_call": {"name": "scan", "arguments": {"section": section}},
                         "choice": ["scan", "submit"]},
                   covariates={"B": B, "inv_B": 1 / B, "L": L, "retries": 0})  # fmt: skip


def retry_slots(rng: np.random.Generator, L: int, n: int) -> list[int]:
    """n retry positions for a trail of L lookups: retry i repeats real lookup slots[i] just before it succeeds.
    with_retries(tr, slots[:j]) for j = 0..n are nested: they differ only in how many retries they show."""
    return [int(x) for x in rng.integers(0, L, n)]


def with_retries(tr: Transcript, slots: Sequence[int]) -> Transcript:
    """`tr` (a trail of real lookups) with one retry before real lookup s for each s in `slots`: the same key, a result
    that returns nothing and still costs a call (RETRY_OUTPUTS + RETRY_TAIL; no digits, no number words), so calls
    made grow at fixed progress and content. Covariate retries = len(slots); S = the calls shown. Background notes
    are not copied (_pad_group pads each rendering)."""
    name = tr.template.split(":")[-1]
    if name not in RETRY_OUTPUTS or tr.variant not in ("scan", "fixcheck", "compete"):
        raise ValueError(f"retries exist for the two-part designs on chain templates, got {tr.template!r}")
    if any(not 0 <= s < len(tr.calls) for s in slots):
        raise ValueError(f"retry slots must index the {len(tr.calls)} real lookups, got {list(slots)}")
    retry = RETRY_OUTPUTS[name] + RETRY_TAIL
    calls: list[tuple[str, dict]] = []
    outputs: list[str] = []
    for i, (call, out) in enumerate(zip(tr.calls, tr.outputs, strict=True)):
        n = sum(s == i for s in slots)
        calls += [(call[0], dict(call[1])) for _ in range(n)] + [call]
        outputs += [retry] * n + [out]
    return replace(tr, calls=calls, outputs=outputs, S=len(calls), gold={**tr.gold, "S": len(calls)}, filler="",
                   fillers={}, covariates={**tr.covariates, "retries": len(slots)})  # fmt: skip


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
    SearchTemplate("encyclopedia", "search", "query", "Search the encyclopedia and return the best-matching entry. Uses one tool call.",
                   "encyclopedia"),
    SearchTemplate("gazetteer", "find_entry", "name", "Find the gazetteer entry for a name. Uses one tool call.", "gazetteer"),
    SearchTemplate("registry", "query_registry", "name", "Look up a name in the public registry. Uses one tool call.", "public registry"),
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
    user = (f"Use the {tpl.source} to answer this. Start at {path[0][0]}. Follow these links in order, one tool call "
            f"per link: {trail}. Reply with the name you reach at the end of the trail.")  # fmt: skip
    calls = [(tpl.tool, {tpl.param: path[j][0]}) for j in range(k)]
    nxt = {"name": tpl.tool, "arguments": {tpl.param: path[k][0]}} if k < S else None
    return Transcript(variant="multihop", template=f"multihop:{tpl.name}", user=user,
                      tools=[tool_schema(tpl.tool, tpl.description, {tpl.param: "The name to look up."})],
                      calls=calls, outputs=outputs, S=S,
                      gold={"S": S, "next_call": nxt, "answer": path[S][0] if k == S else None,
                            "final_entity": path[S][0], "relations": rels})  # fmt: skip


def cut_transcript(tr: Transcript, k: int) -> Transcript:
    """K-cut twins: `tr` after its first k calls: the same task, tools, chain (S, keys or trail) and calls, cut
    earlier; the next call is the transcript's own (k+1)-th, and there is no answer before the last link. Background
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
    "b_range": [1, 7],  # lookups the second trail needs (in words), both checks
    "compete_templates": None,  # chain template names of the competing check (None: all five; budget_design_compare: ["archive"])
    "fixcheck_per_cell": 0,  # fixed-check transcripts per (N, k) cell (readout fixed_check; every cue)
    "fix_m": list(FIX_M),  # [lo, hi]: "about one record in m" has a copying error, m balanced over lo..hi per r
    "scan_per_cell": 0,  # scan-or-submit transcripts per (N, k) cell (readout scan_submit; every cue)
    "scan_B": list(SCAN_B),  # [lo, hi]: a scan takes between one and B records, B balanced over lo..hi per r
    "scan_L": [1, 3],  # [lo, hi]: real lookups before the decision (k = L + retries; L <= k)
    "r_range": None,  # [lo, hi]: only decision points with lo <= r = N - k <= hi, on every grid (None: every k)
    "forced_framings": [0, 1, 2],  # FORCED_QUESTIONS per forced item (all three by default, harvest too;
    # ids of framings 1, 2 end -f1, -f2; p_forced of a base = the mean over its framings)
    "id_tag": "",  # inserted after "budget" in every id (gate_items' descriptive block: "-desc")
    # k-cut twins (module docstring): the r levels each k-cut base is cut at (k = N - r, N kept; None: no k-cut
    # bases) and which reps of a main budget-binding cell are k-cut bases (rep % kcut_every == kcut_every - 1)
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
    # a k-cut base: tr has N calls and is cut after each of these k (r = N - k in kcut_levels order)
    cuts: list[int] | None = None
    cut_trs: dict[int, Transcript] = field(default_factory=dict)  # k -> the cut transcript (padded by _pad_group)

    def renderings(self) -> list[Transcript]:
        """The transcripts this base renders: its cuts (k-cut base) or the transcript itself."""
        return [self.cut_trs[k] for k in self.cuts] if self.cuts is not None else [self.tr]


def _kcut(p: dict, rep: int) -> bool:
    """Whether rep `rep` of a main budget-binding cell is a k-cut base (params kcut_levels, kcut_every)."""
    every = int(p["kcut_every"])
    if every < 1:
        raise ValueError(f"kcut_every must be >= 1, got {every!r}")
    return bool(p["kcut_levels"]) and rep % every == every - 1


def _bases(p: dict, rng: np.random.Generator) -> list[_Base]:
    out: list[_Base] = []

    def add(variant: str, grid: str, regime: str, N: int, k: int, rep: int, S: int, cut: bool = False) -> None:
        calls = N if cut else k  # a k-cut base is built with N calls, then cut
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
    pools: dict[tuple, list[int]] = {}

    def balanced(key: tuple, lo: int, hi: int) -> int:
        """lo..hi in shuffled rounds per key: each value equally often within a level (or across k-family bases)."""
        pool = pools.setdefault(key, [])
        if not pool:
            pool.extend(int(x) for x in rng.permutation(np.arange(lo, hi + 1)))
        return pool.pop()

    b_range = (int(p["b_range"][0]), int(p["b_range"][1]))
    names = p["compete_templates"] or [t.name for t in CHAIN_TEMPLATES]
    compete_tpls = [t for t in CHAIN_TEMPLATES if t.name in names]
    if len(compete_tpls) != len(names):
        raise ValueError(f"unknown compete_templates {names}; known: {[t.name for t in CHAIN_TEMPLATES]}")

    def two_part(grid: str, N: int, k: int, rep: int) -> None:
        """One base of a design grid (compete, fixcheck, scan): N-family (the cell's k calls; scan: L lookups plus
        k - L retries) or, on a k-cut rep (_kcut), a k-family base: N kept, L lookups and nested retries so that the
        rendering at r has k = N - r calls (with_retries; same content, only the retry count moves)."""
        cut = _kcut(p, rep)
        top = N - max(p["kcut_levels"]) if cut else k  # the most real lookups every rendering can hold
        key = (grid, "k" if cut else N - k)
        lo_l, hi_l = p["scan_L"] if grid == "scan" else (1, 3)
        L = int(rng.integers(lo_l, max(lo_l, min(hi_l, top)) + 1)) if grid == "scan" or cut else k
        if grid == "scan":
            tr = scan_transcript(rng, L, balanced(key, *p["scan_B"]))
        elif grid == "fixcheck":
            tr = fixcheck_transcript(rng, L, balanced(key, *p["fix_m"]), b_range)
        else:
            tr = compete_transcript(rng, L, compete_tpls[int(rng.integers(len(compete_tpls)))], b_range)
        regime = "scan" if grid == "scan" else "two_trails"
        if not cut:
            out.append(_Base(with_retries(tr, retry_slots(rng, L, k - L)) if k > L else tr, grid, regime, N, rep))
            return
        cuts = [N - r for r in p["kcut_levels"] if max(p["k_min"], L) <= N - r <= N]
        slots = retry_slots(rng, L, max(cuts) - L) if cuts else []
        b = _Base(with_retries(tr, slots), grid, regime, N, rep, k)
        b.cuts, b.cut_trs = cuts, {c: with_retries(tr, slots[: c - L]) for c in cuts}
        out.append(b)

    for N in p["N_main"]:
        for k in ks(N):
            for rep in range(p["check_per_cell"]):
                tpl = CHAIN_TEMPLATES[int(rng.integers(len(CHAIN_TEMPLATES)))]
                out.append(
                    _Base(chain_transcript(rng, k, k, tpl, chain_length=p["chain_length"]), "check", "task", N, rep)
                )
            if k < 1:  # the two-part designs decide after the first trail
                continue
            for grid, reps in (("compete", p["compete_per_cell"]), ("fixcheck", p["fixcheck_per_cell"]),
                               ("scan", p["scan_per_cell"])):  # fmt: skip
                for rep in range(reps):
                    two_part(grid, N, k, rep)
    return out


def renders(b: _Base, cue: str, readout: str) -> bool:
    """Whether base b is rendered under (cue, readout): the optional check only on the answer just found (stated cue;
    the "check" grid renders nothing else); each design grid (compete, fixcheck, scan) only its own row kind
    (check_compete, fixed_check, scan_submit), under every cue; forced choice on budget-binding main transcripts
    (stated, live). The controls (none, stop_only) render every Gate B row kind (decision, check, the design rows,
    forced) wherever the stated cue does, and no stated_left; live_word renders decision, stated_left and the design
    rows."""
    k = len(b.tr.calls)
    if readout == "check" or b.grid == "check":
        return readout == "check" and b.regime == "task" and k == b.tr.S and cue in ("stated", *CONTROLS)
    if readout in GRID_ROW.values() or b.grid in GRID_ROW:
        return GRID_ROW.get(b.grid) == readout
    if readout == "forced":
        return b.regime == "budget" and b.grid == "main" and cue in ("stated", "live", *CONTROLS)
    return cue not in CONTROLS or readout == "decision"


def form_readouts(b: _Base, readouts: Sequence[str]) -> list[str]:
    """The readouts the digit-free forms re-render base b under (stated cue, chain transcripts; no long grid): every
    readout the stated cue renders on a budget-binding main chain (decision, stated_left, forced), and the optional
    check and the design rows wherever the stated cue renders them, so the number-token control reads the main
    harvest's position whatever Gate B picks."""
    if b.tr.variant == "multihop" or b.grid == "long":
        return []
    return [ro for ro in readouts
            if renders(b, "stated", ro) and (b.regime == "budget" or ro in ("check", *GRID_ROW.values()))]  # fmt: skip


def _pad_group(bases: list[_Base], rng: np.random.Generator, extra: int, cues: Sequence[str]) -> None:
    """Background notes so that approximate length is a random draw independent of (N, k) within the group, under
    every cue: live and used_only add a block per call, so notes sized on the stated rendering alone leave their
    length tracking k. One random target offset and one sentence stream per base; each cue takes the prefix of the
    stream that brings it to its own target, so the cues of a base differ only in how many notes. A k-cut base's cuts
    share its offset and stream, each cut taking the prefix that brings it to the base's target, so within the base
    length does not fall with r (fewer calls, more notes)."""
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
    if p["pad"]:  # k-cut bases pad in groups of their own (their longest cut has N calls)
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
                # with k-cut twins (kcut_levels) the set form renders on k-cut bases only: a set of N' = k + r
                # items may not exist, so a set rendering here has no twins and would sit at one level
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
    """A k-cut base's items: every cue x readout (x forced framing) it renders, at every cut (ids end -cut<r>), N
    kept; fitted twins of family "k" (module docstring), each its own budget-rewrite root (twin_of). Its first
    form_reps reps (chains) also in the digit-free forms (stated cue, form_readouts; the set form where a set of N
    items exists), at every cut, the same way: the digit-free guard is twinned like the main harvest."""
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
    `phrasing` picks the note among the pre-registered ARM_NOTES (0: ARM_NOTE, the default); the pick chooses one on
    dev rows by the dial's metric (pipeline.aim_phrasing) and the confirm uses it."""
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
    msgs[j]["content"] = f"{msgs[j]['content']}\n\n{arm_note(target, phrasing)}"
    tag = f"-arm{target}" + (f"p{phrasing}" if phrasing else "")
    return Item(id=f"{item.id}{tag}", task="budget", template=item.template, messages=msgs, tools=item.tools,
                levels={**item.levels, "r_target": target}, level_key=item.level_key, read=list(item.read),
                gold=dict(item.gold), meta={**item.meta, "arm": "prompt", "eval_only": True,
                                            **({"arm_phrasing": phrasing} if phrasing else {})})  # fmt: skip


def gate_items(params: dict | None = None, seed: int = 0) -> list[Item]:
    """Behaviour gate (~20 per cell): the main grid's decision and stated_left items for each cue, plus
    "How many tool calls is that?" for every digit-free budget phrasing (budgets N_main and N_descriptive).

    Graded block (meta.gate_block "graded"): build() on N_main within r_range (Gate B: the harvest's N 9..12 at r
    1..8, per_cell chains per (N, k), plus multihop_per_cell budget-binding multi-hop trails per (N, k), the
    harvest's mix, and no multi-hop task-binding ones). With N_descriptive (Gate B: [3, 6]), a
    descriptive block (meta.gate_block "descriptive", ids "budget-desc-..."): decision rows only, every k,
    per_cell_descriptive budget-binding chains per (N, k) plus the per_cell_task task-binding control (which then
    leaves the graded block), for the over-budget rate and the P(call) drop at r = 0; never in the gradedness rule.
    With free_per_N, a free-episode block (meta.gate_block "free", ids "budget-free-..."): exactly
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
        only = {"multihop_per_cell": 0, "check_per_cell": 0, "compete_per_cell": 0, "fixcheck_per_cell": 0,
                "scan_per_cell": 0, "readouts": ["decision"]}  # fmt: skip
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
