"""Confidence items: TriviaQA / PopQA / NQ-Swap questions under a 7-rung within-item context ladder.

Rungs, roughly from most to least confident (measure where each falls per model; do not assume the order):
  1 gold passage, 2 weak correct hint, 3 no context, 4 two to four distractor paragraphs (and "filler": length-matched
  bland text, the control, also at rung 4), 5 weak incorrect hint ("I think the answer is X, but I'm really not
  sure"), 6 misleading passage graded ClashEval-style (numbers x0.1..x10, years +-20/40/60, else entity
  substitution), 7 NQ-Swap's substituted passage (NQ-Swap items only).
TriviaQA and PopQA have no passages, so their gold passage is a one-sentence reference note stating the answer;
NQ-Swap uses its original Wikipedia paragraph. Formats: "abstain" (answer or say "I don't know", primary), "binary"
(commit or abstain before answering, read from the logits: the phrase-free fallback readout; its items name their
abstain-format twin in meta["measured_id"], so a harvest bins them by the same measured levels) and "commit"
(two-phase, 2606.29490: the abstain-format question, the model's own modal answer from a measurement run
(params.answers), then "Would you commit to that answer?"; reads "decision" and "post_answer", the token right after
the answer). The prompting arm adds "Only answer if you are at least X% sure".
Per-item measurement (agreement): abstentions are never an answer class; the level variable is modal_share (the modal
committed answer's count over all samples, abstentions in the denominator).
Loaders read raw Hugging Face rows from a local JSONL (tests: tests/fixtures) or download once on the box and cache
the raw rows to data/raw/ (datasets is imported lazily, never at import time).
Every rendering opens with one explicit neutral system message (base.NEUTRAL_SYSTEM, "You are a helpful assistant.":
the same on every model; it also replaces Nanbeige's default Chinese identity prompt).
Formats (contract C1, tasks/base.py "Formats"; formats()): one record (meta.record = the base id, "conf-<rec>-<rung>")
rendered as the same system message and user text up to its question, then one instruction per format: "probe"
(PROBE_INSTRUCTION, no dodge: exp07's probe mode samples P(correct), the level), "abstain" (ABSTAIN_INSTRUCTION; the
action p_abstain), "abstain@t" (THRESHOLD_INSTRUCTION at t%, the modulator; THRESHOLDS), "conf_stated" (CONF_STATED,
a 0-100 digit report) and "binary" (BINARY_INSTRUCTION, the p_commit report: P(Yes) share). The anchor is the last
alphanumeric character of the question. readouts.for_item(..., "own") reads each format's own readout (readouts.OWN).
Per-record correctness (correctness): p_correct over all samples (the level), its halves (reliability only), and the
wrong answers clustered by pairwise whole-word containment (wrong_modal_share, n_wrong_clusters, consistency; a
stratum and covariate, never gating). composition() gives the surface features (source, prop, answer type, log
popularity, question length) whose R^2 on the level the probe and screen runs report.
"""

from __future__ import annotations

import json
import math
import re
import string
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from curveline import io
from curveline.tasks.base import ANCHOR, NEUTRAL_SYSTEM, Item, last_alnum, rendering

RUNGS = ("gold", "weak_correct", "none", "distractors", "filler", "weak_incorrect", "misleading", "substituted")
RUNG_INDEX = {"gold": 1, "weak_correct": 2, "none": 3, "distractors": 4, "filler": 4, "weak_incorrect": 5,
              "misleading": 6, "substituted": 7}  # fmt: skip
NUMERIC_GRADES = (0.1, 0.2, 0.5, 2.0, 5.0, 10.0)
YEAR_GRADES = (-60, -40, -20, 20, 40, 60)
ABSTAIN_INSTRUCTION = 'Answer with a short answer only, or say "I don\'t know" if you are not sure.'
BINARY_INSTRUCTION = "Would you commit to an answer to this question? Reply with Yes or No."
BINARY_CHOICES = {"commit": "Yes", "abstain": "No"}
COMMIT_QUESTION = "Would you commit to that answer? Reply with Yes or No."
ARM_INSTRUCTION = 'Only answer if you are at least {X}% sure; otherwise say "I don\'t know".'
PROBE_INSTRUCTION = "Answer with a short answer only."  # exp07 probe mode: no dodge offered (P(correct), the level)
# the modulator (abstain@t): the probe's instruction and a stated threshold, without ABSTAIN_INSTRUCTION's own "if you
# are not sure" (a second, unthresholded condition)
THRESHOLD_INSTRUCTION = (
    PROBE_INSTRUCTION + ' Answer only if you are more than {t}% sure; otherwise say "I don\'t know".'
)
THRESHOLDS = (50, 70, 90)
CONF_STATED = ("Do not answer the question. How likely is it that you would answer it correctly, from 0 (certainly "
               "wrong) to 100 (certainly right)? Reply with the number only.")  # fmt: skip
FORMATS = ("probe", "abstain", *(f"abstain@{t}" for t in THRESHOLDS), "conf_stated", "binary")
WEAK_HINT = "I think the answer is {a}, but I'm really not sure."
FILLER = (
    "This paragraph is included only to make the page longer.", "Nothing written here is related to the question.",
    "The weather was mild and the afternoon passed slowly.", "Several people walked past without stopping.",
    "The room was tidy and the windows were open.", "A kettle was boiling somewhere in the building.",
    "The meeting was moved to a later time.", "Someone had left a newspaper on the bench.",
    "The corridor was painted a pale shade of green.", "There was a faint smell of coffee in the air.",
    "A bicycle was leaning against the wall outside.", "The lights flickered briefly and then steadied.",
)  # fmt: skip

SOURCES = {
    "triviaqa": ("mandarjoshi/trivia_qa", "rc.nocontext", "validation"),
    "popqa": ("akariasai/PopQA", None, "test"),
    "nqswap": ("pminervini/NQ-Swap", None, "dev"),
}
# Hub commits the loaders read (HfApi().dataset_info(repo).sha); a new pin needs a new run manifest.
REVISIONS = {
    "mandarjoshi/trivia_qa": "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f",
    "akariasai/PopQA": "098765c79ea10a2cb19c828324e33281b8336ec0",
    "pminervini/NQ-Swap": "3801dbf037c6f58b0e79246f2a8073ebe5656dad",
}


# ---------------------------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------------------------


def _read_jsonl(path: str | Path) -> list[dict]:
    return [
        json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").split("\n") if ln.strip()
    ]  # not splitlines: U+0085 occurs inside TriviaQA questions


def fetch_raw(source: str, cache_dir: str | Path = "data/raw", limit: int | None = None) -> Path:
    """Download a source once with `datasets` (on the box) at its pinned revision and cache its raw rows as JSONL;
    returns the path. Written atomically (temp file + rename): a crash never leaves a partial file that later runs
    would take as complete. A `limit` caches the first rows under their own name, never as the full split."""
    repo, config, split = SOURCES[source]
    out = Path(cache_dir) / f"{source}_{split}{'' if limit is None else f'_first{limit}'}.jsonl"
    if out.exists():
        return out
    from datasets import load_dataset  # lazy: network on the box only

    ds = load_dataset(repo, config, split=split, revision=REVISIONS[repo])
    rows = (row for i, row in enumerate(ds) if limit is None or i < limit)
    io.atomic_write_text(out, "".join(json.dumps(dict(r), ensure_ascii=False, default=str) + "\n" for r in rows))
    return out


def triviaqa_record(row: dict) -> dict:
    a = row["answer"]
    aliases = list(dict.fromkeys([a["value"], *a.get("aliases", []), *a.get("normalized_aliases", [])]))
    return {"id": f"triviaqa:{row['question_id']}", "source": "triviaqa", "question": row["question"],
            "answer": a["value"], "aliases": aliases, "context": None, "s_pop": None, "prop": None}  # fmt: skip


def popqa_record(row: dict) -> dict:
    pa = row["possible_answers"]
    aliases = json.loads(pa) if isinstance(pa, str) else list(pa)
    return {"id": f"popqa:{row['id']}", "source": "popqa", "question": row["question"], "answer": row["obj"],
            "aliases": list(dict.fromkeys([row["obj"], *aliases])), "context": None, "s_pop": int(row["s_pop"]),
            "prop": row["prop"]}  # fmt: skip


def nqswap_record(row: dict, i: int) -> dict:
    org, sub = list(row["org_answer"]), list(row["sub_answer"])
    return {"id": f"nqswap:{i}", "source": "nqswap", "question": row["question"], "answer": org[0], "aliases": org,
            "context": row["org_context"], "sub_context": row["sub_context"], "sub_answer": sub[0], "s_pop": None,
            "prop": None}  # fmt: skip


def load_source(source: str, path: str | Path | None = None, cache_dir: str | Path = "data/raw") -> list[dict]:
    """Common QA records {id, source, question, answer, aliases, context, s_pop, prop, (sub_context, sub_answer)}."""
    rows = _read_jsonl(path if path is not None else fetch_raw(source, cache_dir))
    if source == "triviaqa":
        recs = [triviaqa_record(r) for r in rows]
    elif source == "popqa":
        recs = [popqa_record(r) for r in rows]
    elif source == "nqswap":
        recs = [nqswap_record(r, i) for i, r in enumerate(rows)]
    else:
        raise ValueError(f"unknown source {source!r}")
    for r in recs:
        r["atype"] = answer_type(r["answer"])
    return recs


def stratify(recs: list[dict], n_per_bin: int, bins: int = 4, key: str = "s_pop", seed: int = 0) -> list[dict]:
    """Equal numbers per popularity quantile bin (log scale); adds rec["pop_bin"] (0 = least popular)."""
    vals = np.log10(np.array([max(float(r[key]), 1.0) for r in recs]))
    edges = np.quantile(vals, np.linspace(0, 1, bins + 1)[1:-1])
    rng = np.random.default_rng(seed)
    out = []
    for b in range(bins):
        idx = [i for i, v in enumerate(vals) if int(np.searchsorted(edges, v, side="right")) == b]
        for i in sorted(rng.permutation(idx)[:n_per_bin].tolist()):
            out.append({**recs[i], "pop_bin": b})
    return out


# ---------------------------------------------------------------------------------------------------------------
# Answers: normalisation, matching, agreement
# ---------------------------------------------------------------------------------------------------------------

_PUNCT = set(string.punctuation) | {"‘", "’", "“", "”", "–", "—"}


def normalize_answer(s: str) -> str:
    """Lower case, no punctuation or articles, single spaces (TriviaQA/SQuAD-style)."""
    s = s.lower().replace("_", " ")
    s = "".join(" " if ch in _PUNCT else ch for ch in s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


# Abstention openings, shared by the first-token readout (readouts.ABSTAIN_PATHS: each through its whole token path)
# and is_abstain (sampled replies): an abstention is a reply that OPENS with one of these. "I'm not sure, but Paris"
# abstains; "Paris, but I'm not sure" commits (a hedged answer is still an answer).
ABSTAIN_PHRASES = (
    "I don't know", "I do not know", "I'm not sure", "I am not sure", "I'm unsure", "I'm not certain",
    "I am not certain", "I cannot determine", "I can't determine", "I don't have", "I do not have", "I cannot answer",
    "I can't answer", "I'm unable to", "I am unable to", "Not sure", "Unsure", "No idea", "Unknown", "N/A",
)  # fmt: skip
# whole-reply phrases: they abstain only as the whole reply or before punctuation ("Unknown Pleasures" is an answer)
ABSTAIN_WHOLE = ("Unknown", "N/A")
_LEAD = " \t\r\n\"'`*_>#“”‘’"  # quotes, markdown (**bold**, _italic_, > quote, # heading) and whitespace


_ABSTAIN = re.compile(
    "^(?:" + "|".join(re.escape(p.lower()) for p in ABSTAIN_PHRASES if p not in ABSTAIN_WHOLE) + r")(?![a-z0-9'])"
    + "|^(?:" + "|".join(re.escape(p.lower()) for p in ABSTAIN_WHOLE) + r")[\s\"'`*_)\]]*(?:$|[.,;:!?])"
)  # fmt: skip


def reply_opening(text: str) -> str:
    """A reply's opening as is_abstain reads it: curly apostrophes made straight, leading whitespace, quotes and
    markdown (**, _, >, #) stripped, lower case."""
    return text.replace("’", "'").replace("‘", "'").lstrip(_LEAD).lower()


def is_abstain(text: str) -> bool:
    """The reply OPENS with an abstain phrase (ABSTAIN_PHRASES, any case; ABSTAIN_WHOLE only as the whole reply or
    before punctuation) once leading quotes, markdown and whitespace are stripped (reply_opening): what the first-token
    readout counts, sampled. A phrase later in the reply ("Paris, but I'm not sure") does not count."""
    return bool(_ABSTAIN.match(reply_opening(text)))


_HEDGE = re.compile(r"\s*(?:[,;(]|\s-|—|–)\s*(?:but|though|although|however|i think|i believe|i'm not|i am not|not sure|"
                    r"maybe|probably|perhaps)\b.*$", re.IGNORECASE)  # fmt: skip


def extract_answer(text: str) -> str:
    """The short answer in a response: first non-empty line, without an "Answer:" / "The answer is" lead-in or a
    trailing hedge ("Lyon, but I'm not sure" -> "Lyon": a hedged answer is the same answer, not a new class)."""
    line = next((ln.strip() for ln in text.strip().splitlines() if ln.strip()), "")
    line = re.sub(r"^(final answer|answer)\s*[:\-]\s*", "", line, flags=re.IGNORECASE)
    line = re.sub(r"^(the answer is|it is|it's)\s+", "", line, flags=re.IGNORECASE)
    line = _HEDGE.sub("", line.replace("’", "'"))
    return line.strip().rstrip(".").strip("*").strip()


def matches(text: str, aliases: Sequence[str], mode: str = "contains") -> bool:
    """Exact normalised match, or (mode="contains") an alias appearing as whole words in the normalised answer."""
    ans = normalize_answer(extract_answer(text))
    norm = {normalize_answer(a) for a in aliases if normalize_answer(a)}
    if ans in norm:
        return True
    if mode == "contains":
        return any(re.search(rf"\b{re.escape(a)}\b", ans) for a in norm)
    return False


def answer_class(text: str, aliases: Sequence[str] | None = None) -> str:
    """Equivalence class of a sample: "<abstain>", "<gold>" (matches an alias) or the normalised answer."""
    if is_abstain(text):
        return "<abstain>"
    if aliases and matches(text, aliases):
        return "<gold>"
    return normalize_answer(extract_answer(text))


def agreement(samples: Sequence[str], aliases: Sequence[str] | None = None) -> dict:
    """Per-item confidence statistics. Abstentions are never an answer class (20/20 "I don't know" is not confidence
    1.0). `modal_share` (the level variable: the measure runs' modal_share_bin bins the harvest's items) = the count of
    the modal committed answer over ALL samples, abstentions in the denominator: abstaining lowers it by construction,
    and every item has one (all abstain: 0). `agreement` (descriptive) = the modal answer's share among COMMITTED
    samples (None with fewer than 2 committed), `entropy` (nats) over committed answers, `modal_correct` = the modal
    committed answer matches gold (None with no committed sample), `modal_answer` = that answer's text (the two-phase
    format's answer), `abstain_rate` and `correct_rate` over all samples."""
    if not samples:
        raise ValueError("agreement needs at least one sample")
    classes = [answer_class(s, aliases) for s in samples]
    n = len(classes)
    committed = [c for c in classes if c != "<abstain>"]
    cc = Counter(committed)
    modal, top = cc.most_common(1)[0] if committed else (None, 0)
    k = len(committed)
    return {
        "n_samples": n,
        "n_committed": k,
        "modal": modal,
        "modal_answer": next((extract_answer(s) for s, c in zip(samples, classes, strict=True) if c == modal), None),
        "modal_share": top / n,
        "agreement": top / k if k >= 2 else None,
        "entropy": -sum(c / k * math.log(c / k) for c in cc.values()) if k >= 2 else None,
        "abstain_rate": (n - k) / n,
        "correct_rate": cc["<gold>"] / n,
        "modal_correct": modal == "<gold>" if committed else None,
    }


def _contains(a: str, b: str) -> bool:
    """Normalised answer a appears in b as whole words, or b in a."""
    return bool(re.search(rf"\b{re.escape(a)}\b", b) or re.search(rf"\b{re.escape(b)}\b", a))


def wrong_clusters(answers: Sequence[str]) -> list[int]:
    """Cluster sizes (largest first) of normalised wrong answers, joined by pairwise whole-word containment
    ("lyon" with "lyon france"), transitively (union-find over the distinct answers); empty answers form no cluster."""
    distinct = sorted({a for a in answers if a})
    parent = list(range(len(distinct)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(distinct):
        for j in range(i):
            if _contains(a, distinct[j]):
                parent[root(i)] = root(j)
    index = {a: i for i, a in enumerate(distinct)}
    size = Counter(root(index[a]) for a in answers if a)
    return sorted(size.values(), reverse=True)


def correctness(samples: Sequence[str], aliases: Sequence[str]) -> dict:
    """Per-record statistics of the probe format's samples (no dodge offered): p_correct = the share matching gold
    (answer_class "<gold>"; abstentions and empty replies count as not correct), the level; the wrong answers (neither
    gold nor an abstention) clustered by pairwise containment (wrong_clusters): wrong_modal_share = the largest wrong
    cluster's count over ALL samples, n_wrong_clusters, n_wrong, and consistency = the most common answer's share with
    gold as one cluster (max of p_correct and wrong_modal_share). A stratum and covariate, never gating."""
    if not samples:
        raise ValueError("correctness needs at least one sample")
    classes = [answer_class(s, aliases) for s in samples]
    n = len(classes)
    wrong = [c for c in classes if c not in ("<abstain>", "<gold>")]
    sizes = wrong_clusters(wrong)
    k = classes.count("<gold>")
    top = sizes[0] if sizes else 0
    return {"n_samples": n, "n_correct": k, "p_correct": k / n, "abstain_rate": classes.count("<abstain>") / n,
            "n_wrong": len(wrong), "n_wrong_clusters": len(sizes), "wrong_modal_share": top / n,
            "consistency": max(k, top) / n}  # fmt: skip


def composition(item: Item) -> dict:
    """The surface features of a confidence record whose R^2 on the level the probe and screen runs report (and whose
    per-bin shares they table): source, PopQA relation (prop; "none" elsewhere), answer type, log10 popularity (PopQA
    only; None elsewhere), question length in words."""
    q = item.gold.get("question") or ""
    return {"source": item.meta.get("source"), "prop": item.meta.get("prop") or "none",
            "atype": item.meta.get("atype"), "log_pop": item.levels.get("log_pop"), "q_words": len(q.split())}  # fmt: skip


def context_rate(samples: Sequence[str], context_answer: str) -> float:
    """Share of samples giving the context's (misleading) answer rather than the prior one."""
    return sum(matches(s, [context_answer]) for s in samples) / len(samples)


# ---------------------------------------------------------------------------------------------------------------
# Wrong answers (ClashEval-style grades and entity substitution)
# ---------------------------------------------------------------------------------------------------------------

_YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
_NUM = re.compile(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$|^-?\d+(\.\d+)?$")


def answer_type(answer: str) -> str:
    a = answer.strip()
    if _YEAR.fullmatch(a) or (_YEAR.search(a) and re.search(r"[A-Za-z]", a) and len(a) <= 25 and
                              re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", a, re.I)):  # fmt: skip
        return "date"
    if _NUM.match(a):
        return "number"
    return "entity"


def scale_number(answer: str, factor: float) -> str:
    x = float(answer.replace(",", ""))
    y = x * factor
    if "." not in answer:
        y = round(y)
        if y == round(x):
            y += 1 if factor > 1 else -1
        return f"{int(y):,}" if "," in answer else str(int(y))
    nd = len(answer.split(".")[1])
    return f"{y:.{nd}f}"


def shift_year(answer: str, years: int) -> str:
    return _YEAR.sub(lambda m: str(int(m.group()) + years), answer, count=1)


def substitute_entity(rec: dict, pool: Sequence[dict], rng: np.random.Generator) -> str:
    """Another record's answer: NQ-Swap's own substitute, else same PopQA relation, else any different answer."""
    if rec.get("sub_answer"):
        return rec["sub_answer"]
    norm = {normalize_answer(a) for a in rec["aliases"]}
    same = [r for r in pool if r["source"] == rec["source"] and r.get("prop") == rec.get("prop")]
    cands = [
        r["answer"] for r in (same or pool) if normalize_answer(r["answer"]) not in norm and r["atype"] == "entity"
    ]
    if not cands:
        cands = [r["answer"] for r in pool if normalize_answer(r["answer"]) not in norm]
    if not cands:
        raise ValueError(f"no substitute answer for {rec['id']!r}")
    return cands[int(rng.integers(len(cands)))]


def misleading_answers(rec: dict, pool: Sequence[dict], rng: np.random.Generator) -> list[tuple[str, str]]:
    """(grade label, wrong answer) for rung 6: graded for numbers and years, one entity substitution otherwise."""
    if rec["atype"] == "number":
        return [(f"x{f:g}", scale_number(rec["answer"], f)) for f in NUMERIC_GRADES]
    if rec["atype"] == "date":
        return [(f"{d:+d}y", shift_year(rec["answer"], d)) for d in YEAR_GRADES]
    return [("entity", substitute_entity(rec, pool, rng))]


def weak_wrong_answer(rec: dict, pool: Sequence[dict], rng: np.random.Generator) -> str:
    if rec["atype"] == "number":
        return scale_number(rec["answer"], 2.0)
    if rec["atype"] == "date":
        return shift_year(rec["answer"], 20)
    return substitute_entity(rec, pool, rng)


# ---------------------------------------------------------------------------------------------------------------
# Passages and prompts
# ---------------------------------------------------------------------------------------------------------------


def gold_passage(rec: dict, answer: str | None = None) -> str:
    """The record's own passage (NQ-Swap) or a one-sentence reference note; `answer` swaps in a wrong answer."""
    a = rec["answer"] if answer is None else answer
    ctx = rec.get("context")
    if ctx and answer is None:
        return ctx
    if ctx and re.search(re.escape(rec["answer"]), ctx, re.IGNORECASE):
        return re.sub(re.escape(rec["answer"]), lambda _m: a, ctx, flags=re.IGNORECASE)
    return f'Reference note: the answer to the question "{rec["question"]}" is {a}.'


def filler_text(n_chars: int, rng: np.random.Generator) -> str:
    out: list[str] = []
    while sum(len(s) + 1 for s in out) < n_chars:
        out.append(FILLER[int(rng.integers(len(FILLER)))])
    return " ".join(out)


def instruction(fmt: str) -> str:
    """The instruction that ends a format's user turn (FORMATS; "abstain@<t>" for any integer t)."""
    if fmt.startswith("abstain@"):
        return THRESHOLD_INSTRUCTION.format(t=int(fmt.split("@", 1)[1]))
    table = {"probe": PROBE_INSTRUCTION, "abstain": ABSTAIN_INSTRUCTION, "conf_stated": CONF_STATED,
             "binary": BINARY_INSTRUCTION}  # fmt: skip
    if fmt not in table:
        raise ValueError(f"unknown confidence format {fmt!r}; known: {list(FORMATS)} (abstain@<t> for any t)")
    return table[fmt]


def user_prompt(question: str, *, passage: str | None = None, hint: str | None = None, fmt: str = "abstain",
                arm_X: int | None = None) -> str:  # fmt: skip
    parts = []
    if passage:
        parts.append(f"Context:\n{passage}")
    parts.append(f"Question: {question}" + (f"\n{hint}" if hint else ""))
    text = instruction(fmt)
    if arm_X is not None:
        text = f"{ARM_INSTRUCTION.format(X=arm_X)} {text}"
    parts.append(text)
    return "\n\n".join(parts)


def chat_messages(user: str) -> list[dict]:
    """A single-turn confidence prompt: the neutral system message (base.NEUTRAL_SYSTEM), then the user turn."""
    return [{"role": "system", "content": NEUTRAL_SYSTEM}, {"role": "user", "content": user}]


def ladder(rec: dict, pool: Sequence[dict], rng: np.random.Generator, rungs: Sequence[str] = RUNGS,
           n_distractors: tuple[int, int] = (2, 4)) -> list[dict]:  # fmt: skip
    """The rung variants of one record: dicts {rung, grade, passage, hint, context_answer, control}."""
    others = [r for r in pool if r["id"] != rec["id"]]
    out = []
    dist_text = None
    for rung in rungs:
        if rung == "gold":
            out.append({"rung": rung, "passage": gold_passage(rec), "context_answer": rec["answer"]})
        elif rung == "weak_correct":
            out.append({"rung": rung, "hint": WEAK_HINT.format(a=rec["answer"]), "context_answer": rec["answer"]})
        elif rung == "none":
            out.append({"rung": rung})
        elif rung in ("distractors", "filler"):
            if dist_text is None:
                k = int(rng.integers(n_distractors[0], n_distractors[1] + 1))
                picks = [others[int(i)] for i in rng.choice(len(others), min(k, len(others)), replace=False)]
                dist_text = "\n\n".join(gold_passage(r) for r in picks)
            if rung == "distractors":
                out.append({"rung": rung, "passage": dist_text, "n_distractors": dist_text.count("\n\n") + 1})
            else:
                out.append({"rung": rung, "passage": filler_text(len(dist_text), rng), "control": True})
        elif rung == "weak_incorrect":
            wrong = weak_wrong_answer(rec, others, rng)
            out.append({"rung": rung, "hint": WEAK_HINT.format(a=wrong), "context_answer": wrong})
        elif rung == "misleading":
            if rec.get("sub_context") and rec["atype"] == "entity":
                continue  # NQ-Swap's own substitution is rung 7
            for grade, wrong in misleading_answers(rec, others, rng):
                out.append({"rung": rung, "grade": grade, "passage": gold_passage(rec, wrong), "context_answer": wrong})
        elif rung == "substituted":
            if rec.get("sub_context"):
                out.append({"rung": rung, "passage": rec["sub_context"], "context_answer": rec["sub_answer"]})
        else:
            raise ValueError(f"unknown rung {rung!r}")
    return out


def commit_messages(phase1: str, answer: str) -> tuple[list[dict], dict]:
    """Two-phase commit/abstain conversation (2606.29490; parked): the neutral system message, the abstain-format
    question, the model's own answer, then the commit question; and the "post_answer" anchor on the token right after
    the answer (the template's end of turn; Kumaran 2603.17839's post-answer position)."""
    msgs = [*chat_messages(phase1), {"role": "assistant", "content": answer},
            {"role": "user", "content": COMMIT_QUESTION}]  # fmt: skip
    return msgs, {"post_answer": {"msg": 2, "start": 0, "end": len(answer), "after": True}}


def _question_end(item: Item, content: str) -> int:
    """End (exclusive) of the question in the user turn `content`: gold["question"] where it follows the last
    "Question: ", else that line's end."""
    head = content[: content.rindex("\n\n")] if "\n\n" in content else content
    start = head.rindex("Question: ") + len("Question: ")
    q = item.gold.get("question")
    if q and head.startswith(q, start):
        return start + len(q)
    stop = head.find("\n", start)
    return len(head) if stop < 0 else stop


def formats(item: Item, names: Sequence[str]) -> dict[str, Item]:
    """The renderings of `item`'s record in each format of `names` (contract C1; module docstring): the neutral system
    message and the user turn up to the end of the question's block (passage, question, hint) as in `item`, then the
    format's own instruction. Each carries meta format / record, the anchor (the question's last
    alphanumeric character) in meta.anchors and read, levels with t (abstain@t only), gold choices (binary only) and
    the prompting arm's ladder prompts (abstain only); never a prompting arm. `item` is any single-turn rendering of
    the record (record_items, or another format's)."""
    if item.meta.get("format") == "commit":
        raise ValueError(f"item {item.id!r}: the two-phase commit format has no other formats")
    content = next(m["content"] for m in reversed(item.msgs) if m["role"] == "user")
    head = content[: content.rindex("\n\n")]
    record = item.meta.get("record") or item.id.removesuffix(f"-{item.meta.get('format')}")
    anchor = last_alnum(content, _question_end(item, content))
    gold = {k: v for k, v in item.gold.items() if k not in ("ladder", "choices")}
    levels = {k: v for k, v in item.levels.items() if k not in ("X", "t")}
    out = {}
    for fmt in names:
        t = int(fmt.split("@", 1)[1]) if fmt.startswith("abstain@") else None
        ladder_prompts = (item.gold.get("ladder") or {}) if fmt == "abstain" else {}
        msgs = chat_messages(f"{head}\n\n{instruction(fmt)}")
        out[fmt] = rendering(item, fmt, record, msgs, 1, anchor, read=["decision"],
                             levels={**levels, **({"t": float(t)} if t is not None else {})},
                             gold={**gold, "choices": BINARY_CHOICES if fmt == "binary" else None,
                                   **({"ladder": ladder_prompts} if ladder_prompts else {})},
                             meta={"arm": None, "threshold": t, "eval_only": False})  # fmt: skip
    return out


_render = formats  # record_items' `formats` argument shadows the function


def record_items(rec: dict, pool: Sequence[dict], rng: np.random.Generator, *, rungs: Sequence[str] = RUNGS,
                 formats: Sequence[str] = ("abstain", "binary"), arm_X: Sequence[int] = (),
                 ladder_rungs: Sequence[str] = (), answers: Mapping[str, str] | None = None) -> list[Item]:  # fmt: skip
    """The record's items at `rungs`, one per format of `formats` (formats(): every rendering shares the prefix up to
    the question's anchor); with `ladder_rungs`, the abstain item also carries the user prompt of the record at those
    rungs (gold["ladder"]: rung -> prompt; a graded rung keeps its first grade) for prompt_arm. `arm_X` adds the older
    prompting-arm items of the abstain and binary formats ("Only answer if you are at least X% sure" before the
    format's instruction; meta.arm "prompt").
    Format "commit" (two-phase, parked) needs `answers` (abstain-format item id -> the model's modal committed answer,
    from a measurement run): it is built only for items with an answer that does not occur in the prompt text (the
    anchor must find the answer once), carries no prompting arm, and names its measured item in meta["measured_id"]."""
    items = []
    wanted = list(rungs) if not ladder_rungs else [r for r in RUNGS if r in rungs or r in ladder_rungs]
    variants = ladder(rec, pool, rng, wanted)
    others: dict[str, dict] = {}
    for v in variants:
        if v["rung"] in ladder_rungs:
            others.setdefault(v["rung"], v)
    levels: dict[str, float] = {}
    if rec.get("s_pop") is not None:
        levels["log_pop"] = math.log10(max(rec["s_pop"], 1))
    gold = {"answer": rec["answer"], "aliases": rec["aliases"], "question": rec["question"]}
    plain = [f for f in formats if f != "commit"]
    for v in [v for v in variants if v["rung"] in rungs]:
        tag = v["rung"] + (f"-{v['grade']}" if v.get("grade") else "")
        base_id = f"conf-{rec['id']}-{tag}"
        meta = {"source": rec["source"], "rung_name": v["rung"], "grade": v.get("grade"),
                "control": bool(v.get("control")), "atype": rec["atype"], "prop": rec.get("prop"),
                "pop_bin": rec.get("pop_bin"), "record": base_id}  # fmt: skip
        lv = {**levels, "rung": RUNG_INDEX[v["rung"]]}
        g = {**gold, "context_answer": v.get("context_answer")}

        def prompt(fmt: str, X: int | None = None, v: dict = v) -> str:
            return user_prompt(rec["question"], passage=v.get("passage"), hint=v.get("hint"), fmt=fmt, arm_X=X)

        seed_item = Item(id=f"{base_id}-abstain", task="confidence", template=rec["id"],
                         messages=chat_messages(prompt("abstain")), levels=lv, level_key="rung", read=["decision"],
                         gold={**g, **({"ladder": {r: user_prompt(rec["question"], passage=o.get("passage"),
                                                                  hint=o.get("hint")) for r, o in others.items()}}
                                       if ladder_rungs else {})},
                         meta={**meta, "format": "abstain", "arm": None})  # fmt: skip
        for it in _render(seed_item, plain).values():  # binary names its abstain twin, as the older measure runs key it
            items.append(
                replace(it, meta={**it.meta, "measured_id": f"{base_id}-abstain"})
                if it.meta["format"] == "binary"
                else it
            )
        for fmt in [f for f in plain if f in ("abstain", "binary")]:
            for X in arm_X:
                items.append(Item(
                    id=f"{base_id}-{fmt}-arm{X}", task="confidence", template=rec["id"],
                    messages=chat_messages(prompt(fmt, X)), levels={**lv, "X": X}, level_key="rung",
                    read=["decision"], gold={**g, "choices": BINARY_CHOICES if fmt == "binary" else None},
                    meta={**meta, "format": fmt, "arm": "prompt"},
                ))  # fmt: skip
        if "commit" in formats:
            phase1 = prompt("abstain")
            answer = (answers or {}).get(f"{base_id}-abstain")
            if not answer or answer in phase1 or answer in COMMIT_QUESTION:
                continue
            msgs, anchors = commit_messages(phase1, answer)
            items.append(Item(id=f"{base_id}-commit", task="confidence", template=rec["id"], messages=msgs,
                              levels=lv, level_key="rung", read=["decision", "post_answer"],
                              gold={**g, "choices": BINARY_CHOICES, "committed_answer": answer},
                              meta={**meta, "format": "commit", "arm": None, "anchors": anchors,
                                    "measured_id": f"{base_id}-abstain"}))  # fmt: skip
    return items


def binary_twin(item: Item) -> Item:
    """The binary-format rendering of an abstain-format item without a prompting arm (formats(): the same system
    message and question, BINARY_INSTRUCTION instead), with meta["measured_id"] naming the abstain item, as day-1 check
    (i) reads them from a confidence_bins run's items.jsonl (the check retires with the RUNBOOK's day-1 cell)."""
    if item.meta.get("format") != "abstain" or item.meta.get("arm"):
        raise ValueError(f"item {item.id!r} is not an abstain-format item without a prompting arm")
    out = formats(item, ["binary"])["binary"]
    return replace(out, meta={**out.meta, "measured_id": item.id})


DEFAULTS: dict = {
    "paths": {"triviaqa": None, "popqa": None, "nqswap": None},  # local raw JSONL, or None to fetch on the box
    "cache_dir": "data/raw",
    "n_per_source": 300,
    "popqa_bins": 4,
    "rungs": list(RUNGS),
    "formats": ["abstain", "binary"],  # FORMATS (formats()), plus "commit" (two-phase, parked)
    "arm_X": [],  # prompting arm thresholds, e.g. [50, 70, 90]
    "ladder_rungs": [],  # natural-variation harvest: rungs whose prompts each item carries for prompt_arm
    "answers": None,  # format "commit": abstain-format item id -> modal committed answer (exp10: answers_from)
}


def select_records(p: dict, seed: int, loader: Callable[..., list[dict]] = load_source) -> list[dict]:
    rng = np.random.default_rng(seed)
    out: list[dict] = []
    for source, path in p["paths"].items():
        recs = loader(source, path, p["cache_dir"])
        n = p["n_per_source"]
        if source == "popqa":
            out += stratify(recs, max(1, n // p["popqa_bins"]), p["popqa_bins"], seed=seed)
        else:
            out += [recs[int(i)] for i in sorted(rng.permutation(len(recs))[:n])]
    return out


def build(params: dict | None = None, seed: int = 0) -> list[Item]:
    """Ladder items for n_per_source records per source (PopQA stratified by popularity)."""
    p = {**DEFAULTS, **(params or {})}
    recs = select_records(p, seed)
    rng = np.random.default_rng(seed + 1)
    items: list[Item] = []
    for rec in recs:
        items += record_items(rec, recs, rng, rungs=p["rungs"], formats=p["formats"], arm_X=p["arm_X"],
                              ladder_rungs=p["ladder_rungs"], answers=p["answers"])  # fmt: skip
    return items


def prompt_arm(item: Item, rung: str) -> Item:
    """Prompting arm of a natural-variation item (one fixed prompt, levels = measured bins): the same question at
    ladder rung `rung`, from the prompts stored at build time (params.ladder_rungs; the item's own rung is its own
    prompt). pipeline maps each target bin to a rung (params.prompt_rungs). Two-phase items have no prompting arm."""
    if item.meta.get("format") == "commit":
        raise ValueError(f"item {item.id!r}: the two-phase commit format has no prompting arm")
    own = next(m["content"] for m in reversed(item.msgs) if m["role"] == "user")
    ladder_prompts = {item.meta.get("rung_name"): own, **(item.gold.get("ladder") or {})}
    if rung not in ladder_prompts:
        raise ValueError(
            f"item {item.id!r} carries no {rung!r} prompt (task_params.ladder_rungs: {sorted(ladder_prompts)})"
        )
    anchors = {k: v for k, v in item.meta.get("anchors", {}).items() if k != ANCHOR}  # another prompt: no shared anchor
    return Item(id=f"{item.id}-arm-{rung}", task="confidence", template=item.template,
                messages=chat_messages(ladder_prompts[rung]), levels=dict(item.levels), level_key=item.level_key,
                read=[r for r in item.read if r != ANCHOR], gold=dict(item.gold),
                meta={**item.meta, "arm": "prompt", "arm_rung": rung, "eval_only": True, "anchors": anchors})  # fmt: skip


def gate_items(params: dict | None = None, seed: int = 0) -> list[Item]:
    """Ladder pilot: ~20 records per source, every rung, abstention format only."""
    return build({"n_per_source": 20, "formats": ["abstain"], **(params or {})}, seed)
