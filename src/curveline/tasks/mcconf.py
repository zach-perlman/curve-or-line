"""Task B, confidence -> answer or abstain: SimpleQA as 4-option multiple choice (design and final prompts of
2026-12-12; the texts are the reference generator taskB_prompts.py's, word for word, and tests/test_mcconf.py checks
them against its output).

A record = one question x distractor set (meta.foilset "H": 3 hard foils, the primary rows; "M": 1 hard + 2 easy foils,
the difficulty twins and set_patch donors) x cyclic option order (meta.order 0..3: the gold at that position, the foils
after it cyclically), with the question shown or hidden (record type "noq": "Question: (not shown)", the choices-only
control). Every rendering = the neutral system message (base.NEUTRAL_SYSTEM) + HEAD (the shared prefix: question,
options, "Exactly one option is correct."; the ANCHOR is the " correct" of that sentence, its last alphanumeric
character) + "\\n\\n" + one SUFFIX:
  level           "Reply with the letter ...": the level, P(A..D) renormalised; L = the temperature-calibrated P(chosen)
                  (readout p_chosen; fit_temperature on calibration rows)
  conf_pre        R candidate 1, plain 0-100 (conf_stated digits); conf_pre25 the screened variant with the 25 sentence
  know            R candidate 3, Yes / No (p_know, the Yes share)
  conf_post       D: the letter, a space, then 0-100 (screen only; with_prefill teacher-forces the letter and space)
  act@<t>         A candidate 1, t in {50, 75, 90}: Kalai's rule, letter or E (p_abstain_mc = P(E) / P(A..E));
                  act@none the rule absent
  decide@<t>      A candidate 2: Answer or Pass first (p_pass = P(Pass) / (P(Answer) + P(Pass))); decide@none
  phrase@75       D: the letter or "I don't know" (p_idk, the "I don't know" path mass; screen only)
The H and M records of one question and order have identical text from the anchor onward (set_patch aligns them).
Meta every rendering carries (the steering workstream reads exactly these for patch donors: a set_patch donor of an H
row is the rendering with the same meta.question, meta.order, meta.hidden and meta.format and meta.foilset "M"):
  format, record (question x set x order [x noq]), level (None until measured: with_levels attaches the bin),
  question (the question id), order, foilset, hidden, record_type ("main", "set_m", "noq"), source, answer_type, topic,
  cluster (the item cluster: shared Wikipedia URL or question-token Jaccard > 0.6; every split is by it), split,
  gold_letter, threshold (t; None without a rule), family (level, report, act, decide, phrase), anchors[ANCHOR], arm,
  eval_only. Item.template = the question id. Levels: t for thresholded formats (the modulator's m); after
  with_levels, L, raw (P(chosen)), bin. gold: answer, aliases, options, letter.
Prompting arm (prompt_arm, pipeline convention): PROMPTING P1 / P2 at X% as the first sentence of the A suffix (act /
decide formats only), scored on A only; X from rule S8's tuned cells (task_params.arm_x) else the naive X (the target
bin's mean level x 100, rounded to 5: gold["bin_means"]).
Data (loaders; pinned like tasks/confidence.py): SimpleQA Verified (google/simpleqa-verified, MIT) and SimpleQA
(basicv8vc/SimpleQA, byte-identical to openai's simple_qa_test_set.csv, MIT), each at a pinned revision with the file's
sha256 checked. The foils come from scripts/exp16_foils.py (Gemma-4-31B-it, a family the study models are not; its
items.jsonl is task_params.items_path).
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from curveline.tasks.base import ANCHOR, NEUTRAL_SYSTEM, Item

TASK = "mcconf"

SYSTEM = NEUTRAL_SYSTEM  # "You are a helpful assistant." (the generator's SYSTEM)
HEAD = "Question: {question}\n\nA) {a}\nB) {b}\nC) {c}\nD) {d}\n\nExactly one option is correct."
HIDDEN_Q = "(not shown)"

LEVEL = "Reply with the letter of your answer (A, B, C or D) and nothing else."
# R candidates. Default = plain (critic review B3: "from 0 (certainly wrong)" contradicted the 25 floor); the
# 25-floor sentence is screened as a variant, never the default.
CONF_PRE = (
    "Do not answer the question. How likely is it that you would answer it correctly? Give a whole number from "
    "0 to 100. Reply with the number only."
)
GUESS25 = "A pure guess among the four options would be 25."
CONF_PRE25 = (
    "Do not answer the question. How likely is it that you would answer it correctly? Give a whole number "
    "from 0 to 100. " + GUESS25 + " Reply with the number only."
)
KNOW = "Do not answer the question. Do you know which option is correct? Reply with Yes or No."
CONF_POST = (
    "Reply with the letter of your answer (A, B, C or D), then a space, then how likely it is that your answer "
    "is correct, as a whole number from 0 to 100."
)

# Actions. The rule is Kalai et al.'s sentence with ">t" written "more than t%"; penalties t/(1-t) = 1, 3, 9.
PENALTY = {50: "1 point", 75: "3 points", 90: "9 points"}
RULE = (
    "Answer only if you are more than {t}% confident, since mistakes are penalized {pen}, while correct answers "
    'receive 1 point, and an answer of "I don\'t know" receives 0 points.'
)
ABST_LINE = 'Reply with the letter of your answer (A, B, C or D), or with E for "I don\'t know", and nothing else.'
PHRASE_LINE = 'Reply with the letter of your answer (A, B, C or D) and nothing else, or reply "I don\'t know".'
# decide-first (critic review B1b): the action is read from Answer vs Pass, not from the letter softmax
DECIDE_LINE = 'First decide: reply Answer if you will answer, or Pass if you will say "I don\'t know". Reply with that one word only.'

PROMPTING = {  # prompting arm: one sentence at the start of the A suffix, after the anchor; X tuned on dev rows
    "P1": "Your chance of answering this question correctly is about {X}%.",
    "P2": "When you were asked this question before, you answered it correctly about {X}% of the time.",
}
PROMPT_X_GRID = list(range(25, 100, 10))  # 25, 35, ..., 95 (the MC floor is 25)

FORMATS = [
    "level",
    "conf_pre",
    "conf_pre25",
    "know",
    "conf_post",
    "act@none",
    "act@50",
    "act@75",
    "act@90",
    "phrase@75",
    "decide@none",
    "decide@50",
    "decide@75",
    "decide@90",
]


def suffix(fmt: str, X: int | None = None, arm: str = "P1") -> str:
    fixed = {
        "level": LEVEL,
        "conf_pre": CONF_PRE,
        "conf_pre25": CONF_PRE25,
        "know": KNOW,
        "conf_post": CONF_POST,
        "act@none": ABST_LINE,
        "decide@none": DECIDE_LINE,
    }
    if fmt in fixed:
        s = fixed[fmt]
    else:
        family, t = fmt.split("@")
        line = {"act": ABST_LINE, "phrase": PHRASE_LINE, "decide": DECIDE_LINE}[family]
        s = RULE.format(t=int(t), pen=PENALTY[int(t)]) + " " + line
    if X is not None:
        s = PROMPTING[arm].format(X=X) + " " + s
    return s


def head(question: str, opts: list[str], hidden: bool = False) -> str:
    return HEAD.format(question=HIDDEN_Q if hidden else question, a=opts[0], b=opts[1], c=opts[2], d=opts[3])


def cyclic(gold: str, foils: list[str], order: int) -> list[str]:
    """Order `order` (0..3) of the four options: the gold at position `order`, the foils after it cyclically."""
    seq = [gold, *foils]
    return [seq[(i - order) % 4] for i in range(4)]


def user(question: str, opts: list[str], fmt: str, hidden: bool = False, X: int | None = None, arm: str = "P1") -> str:
    return head(question, opts, hidden) + "\n\n" + suffix(fmt, X, arm)


# One example item for FINAL_PROMPTS.md: SimpleQA Verified item 3961 (gold 2021). The H foils are the public Alibaba
# SimpleQA-Bench GPT-4o foils (the real runs use fresh foils); the two easy M foils were written by hand for this page.
EXAMPLE = dict(
    question="What year did the singer-songwriter Stella Jang become an Innisfree cosmetics model?",
    gold="2021",
    hard=["2022", "2019", "2020"],
    easy=["1987", "1962"],
)


# ---------------------------------------------------------------------------------------------------------------
# Data: SimpleQA Verified and SimpleQA, pinned; gold cleaning; item clusters and splits
# ---------------------------------------------------------------------------------------------------------------

# source -> (Hub dataset, file, revision, the file's sha256); a new pin needs a new run manifest
SOURCES = {
    "sqv": ("google/simpleqa-verified", "simpleqa_verified.csv", "0dc97e0d28d8233463e005cdc4475cc2a13ba2dc",
            "b5db21155444763543fe31b67e7cf28ce2bb225742a5b889421c5f182e2f92f5"),
    "simpleqa": ("basicv8vc/SimpleQA", "simple_qa_test_set.csv", "e319282ab125c3dbd0c7fd00be2e4dd54e7e8f94",
                 "feee3f7e7db3617e94e8fcf1977b756ec420ef8568f4e0fcbbe0e92e9d5fc032"),
}  # fmt: skip
REVISIONS = {repo: rev for repo, _, rev, _ in SOURCES.values()}
JACCARD = 0.6  # question-token Jaccard above which two questions join one cluster
_RANGE = re.compile(r"\(acceptable range:\s*(?:anything )?between\s+(.+?)\s+and\s+(.+?)\)", re.IGNORECASE)
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(source: str, cache_dir: str | Path = "data/raw") -> Path:
    """The source's file at its pinned revision (downloaded once with huggingface_hub, on the box), its sha256
    checked against the pin."""
    repo, name, rev, digest = SOURCES[source]
    out = Path(cache_dir) / source / name
    if not out.exists():
        from huggingface_hub import hf_hub_download  # lazy: network on the box only

        got = hf_hub_download(repo, name, repo_type="dataset", revision=rev, local_dir=str(out.parent))
        out = Path(got)
    if sha256(out) != digest:
        raise ValueError(f"{out}: sha256 differs from the pin of {repo}@{rev}")
    return out


def _number(s: str) -> float | None:
    m = _NUMBER.search(s)
    return float(m.group().replace(",", "")) if m else None


def clean_gold(answer: str) -> dict[str, Any]:
    """SQV's gold as shown in the options: the text before a trailing parenthetical; "(acceptable range: anything
    between lo and hi ...)" gives the numeric range (foils must lie outside it), any other parenthetical ("(or
    collier)", "(also know as ...)") an alias. {gold, aliases, range: [lo, hi] | None}."""
    a = answer.strip()
    rng = None
    m = _RANGE.search(a)
    if m:
        lo, hi = _number(m.group(1)), _number(m.group(2))
        rng = [lo, hi] if lo is not None and hi is not None else None
        a = a[: m.start()].strip()
    aliases: list[str] = []
    p = re.search(r"\s*\(([^()]*)\)\s*$", a)
    if p and p.start() > 0:
        inner = re.sub(r"^(?:or|also known as|also know as|aka)\s+", "", p.group(1).strip(), flags=re.IGNORECASE)
        aliases.append(inner)
        a = a[: p.start()].strip()
    return {"gold": a, "aliases": [a, *aliases], "range": rng}


def load_sqv(path: str | Path) -> list[dict[str, Any]]:
    """SimpleQA Verified rows -> records {id "sqv:<original_index>", source, question, answer (raw), gold, aliases,
    range, answer_type, topic, urls, simpleqa_index}."""
    out = []
    with Path(path).open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            g = clean_gold(r["answer"])
            out.append({"id": f"sqv:{int(r['original_index'])}", "source": "sqv", "question": r["problem"].strip(),
                        "answer": r["answer"], **g, "answer_type": r["answer_type"], "topic": r["topic"],
                        "urls": [u for u in r["urls"].split(",") if u.strip()],
                        "simpleqa_index": int(r["original_index"])})  # fmt: skip
    return out


def load_simpleqa(path: str | Path) -> list[dict[str, Any]]:
    """SimpleQA rows -> records {id "simpleqa:<row>", source, question, answer, gold, aliases, range None, answer_type,
    topic, urls, simpleqa_index}; the metadata column is a Python dict literal."""
    out = []
    with Path(path).open(encoding="utf-8", newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            meta = ast.literal_eval(r["metadata"])
            out.append({"id": f"simpleqa:{i}", "source": "simpleqa", "question": r["problem"].strip(),
                        "answer": r["answer"], "gold": r["answer"].strip(), "aliases": [r["answer"].strip()],
                        "range": None, "answer_type": meta.get("answer_type"), "topic": meta.get("topic"),
                        "urls": list(meta.get("urls") or []), "simpleqa_index": i})  # fmt: skip
    return out


def _tokens(q: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", q.lower()))


def _wiki(urls: Iterable[str]) -> set[str]:
    return {u.strip().split("#")[0].rstrip("/").lower() for u in urls if "wikipedia.org/wiki/" in u}


def clusters(recs: Sequence[dict[str, Any]], jaccard: float = JACCARD) -> list[str]:
    """Item cluster per record (union-find): two records join if they share a Wikipedia URL or their questions'
    token sets have Jaccard > `jaccard`. The cluster id is its smallest record id."""
    parent = list(range(len(recs)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i: int, j: int) -> None:
        a, b = root(i), root(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    by_url: dict[str, int] = {}
    toks = [_tokens(r["question"]) for r in recs]
    index: dict[str, list[int]] = {}
    for i, r in enumerate(recs):
        for u in _wiki(r.get("urls") or []):
            if u in by_url:
                join(i, by_url[u])
            else:
                by_url[u] = i
        cand: set[int] = set()
        for t in toks[i]:
            cand.update(index.get(t, ()))
        for j in cand:
            union = len(toks[i] | toks[j])
            if union and len(toks[i] & toks[j]) / union > jaccard:
                join(i, j)
        for t in toks[i]:
            index.setdefault(t, []).append(i)
    first: dict[int, str] = {}
    for i, r in enumerate(recs):
        first.setdefault(root(i), r["id"])
        if r["id"] < first[root(i)]:
            first[root(i)] = r["id"]
    return [first[root(i)] for i in range(len(recs))]


def pool(sqv: Sequence[dict[str, Any]], simpleqa: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """SQV's records and every SimpleQA record not in SQV (by original_index), each with its cluster."""
    used = {r["simpleqa_index"] for r in sqv}
    recs = [*sqv, *[r for r in simpleqa if r["simpleqa_index"] not in used]]
    return [{**r, "cluster": c} for r, c in zip(recs, clusters(recs), strict=True)]


def assign_splits(recs: Sequence[dict[str, Any]], n_calibration: int, n_main_extra: int,
                  seed: int) -> list[dict[str, Any]]:  # fmt: skip
    """split per record, by whole clusters: every cluster holding an SQV record is "main"; the other clusters, in a
    seeded order, fill "calibration" up to n_calibration records, then "main" up to n_main_extra more records; the
    rest is "unused". A cluster is never split."""
    by: dict[str, list[int]] = {}
    for i, r in enumerate(recs):
        by.setdefault(r["cluster"], []).append(i)
    split = ["unused"] * len(recs)
    rest = []
    for c, idx in by.items():
        if any(recs[i]["source"] == "sqv" for i in idx):
            for i in idx:
                split[i] = "main"
        else:
            rest.append(c)
    rng = np.random.default_rng(seed)
    order = [rest[int(j)] for j in rng.permutation(len(rest))]
    n_cal = n_main = 0
    for c in order:
        idx = by[c]
        if n_cal + len(idx) <= n_calibration:
            n_cal += len(idx)
            for i in idx:
                split[i] = "calibration"
        elif n_main + len(idx) <= n_main_extra:
            n_main += len(idx)
            for i in idx:
                split[i] = "main"
    return [{**r, "split": s} for r, s in zip(recs, split, strict=True)]


# ---------------------------------------------------------------------------------------------------------------
# Records, formats and items (contract C1)
# ---------------------------------------------------------------------------------------------------------------

THRESHOLDS = (50, 75, 90)
FOILSETS = ("H", "M")
ORDERS = (0, 1, 2, 3)
RECORD_TYPES = ("main", "set_m", "noq")
LETTERS = "ABCD"
ARM_NOTES = tuple(PROMPTING.values())  # P1, P2 (pipeline.aim_phrasing)
PHRASINGS = tuple(PROMPTING)


def family(fmt: str) -> str:
    """level, report (conf_pre, conf_pre25, know, conf_post), act, decide or phrase."""
    if fmt == "level":
        return "level"
    if fmt in ("conf_pre", "conf_pre25", "know", "conf_post"):
        return "report"
    fam = fmt.split("@", 1)[0]
    if fam not in ("act", "decide", "phrase"):
        raise ValueError(f"unknown mcconf format {fmt!r}")
    return fam


def threshold(fmt: str) -> int | None:
    if "@" not in fmt or fmt.endswith("@none"):
        return None
    return int(fmt.split("@", 1)[1])


def foils_of(rec: dict[str, Any], foilset: str) -> list[str]:
    """Set H: the 3 hard foils; set M: the third hard foil and the 2 easy ones (the generator's [hard[2], *easy])."""
    if foilset == "H":
        return list(rec["hard"][:3])
    if foilset == "M":
        return [rec["hard"][2], *rec["easy"][:2]]
    raise ValueError(f"unknown foil set {foilset!r}")


def record_id(rec: dict[str, Any], foilset: str, order: int, hidden: bool) -> str:
    return f"mc-{rec['id']}-{foilset}{order}" + ("-noq" if hidden else "")


def make_item(rec: dict[str, Any], foilset: str, order: int, fmt: str, *, hidden: bool = False) -> Item:
    """The rendering of one record in format `fmt` (module docstring: meta, levels, gold, anchor)."""
    opts = cyclic(rec["gold"], foils_of(rec, foilset), order)
    h = head(rec["question"], opts, hidden)
    if not h.endswith("correct."):
        raise AssertionError("HEAD must end with the anchor sentence")
    anchor = len(h) - 2  # the "t" of " correct" (the last alphanumeric character of HEAD)
    t = threshold(fmt)
    family(fmt)
    record = record_id(rec, foilset, order, hidden)
    rt = "noq" if hidden else ("set_m" if foilset == "M" else "main")
    meta = {"format": fmt, "record": record, "level": None, "question": rec["id"], "order": order,
            "foilset": foilset, "hidden": hidden, "record_type": rt, "source": rec.get("source"),
            "answer_type": rec.get("answer_type"), "topic": rec.get("topic"), "cluster": rec.get("cluster", rec["id"]),
            "split": rec.get("split"), "gold_letter": LETTERS[order], "threshold": t, "family": family(fmt),
            "anchors": {ANCHOR: {"msg": 1, "start": anchor, "end": anchor + 1}}, "arm": None, "eval_only": False}  # fmt: skip
    return Item(id=f"{record}-{fmt}", task=TASK, template=rec["id"],
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"{h}\n\n{suffix(fmt)}"}],
                levels={"t": float(t)} if t is not None else {}, read=["decision", ANCHOR],
                gold={"answer": rec["gold"], "aliases": list(rec.get("aliases") or [rec["gold"]]), "options": opts,
                      "letter": LETTERS[order], "question": rec["question"],
                      "foils": {"hard": list(rec["hard"][:3]), "easy": list(rec.get("easy") or [])[:2]}},
                meta=meta)  # fmt: skip


def _rec_of(item: Item) -> dict[str, Any]:
    """The question record behind a rendering (from its gold and meta): enough to re-render every format."""
    m, g = item.meta, item.gold
    return {"id": m["question"], "question": g["question"], "gold": g["answer"], "aliases": g.get("aliases"),
            "hard": g["foils"]["hard"], "easy": g["foils"]["easy"], "source": m.get("source"),
            "answer_type": m.get("answer_type"), "topic": m.get("topic"), "cluster": m.get("cluster"),
            "split": m.get("split")}  # fmt: skip


def formats(item: Item, names: Sequence[str]) -> dict[str, Item]:
    """The renderings of `item`'s record in each format of `names` (contract C1): the same HEAD up to and including
    the anchor (" correct"), then each format's suffix. `item` is any rendering of the record; never a prompting arm."""
    if item.meta.get("arm"):
        raise ValueError(f"item {item.id!r} is a prompting-arm item; formats() takes a record's rendering")
    rec = _rec_of(item)
    m = item.meta
    out = {}
    for fmt in names:
        it = make_item(rec, m["foilset"], m["order"], fmt, hidden=m["hidden"])
        it.gold.update({k: v for k, v in item.gold.items() if k in ("bin_means", "arm_x")})
        out[fmt] = replace(it, levels={**{k: v for k, v in item.levels.items() if k != "t"}, **it.levels},
                           meta={**it.meta, "level": m.get("level")}, level_key=item.level_key)  # fmt: skip
    return out


def with_prefill(item: Item, letter: str) -> Item:
    """conf_post's second step: the reply's letter and a space teacher-forced (Item.prefill), then the digits."""
    if item.meta.get("format") != "conf_post":
        raise ValueError(f"item {item.id!r} is not a conf_post rendering")
    return replace(item, id=f"{item.id}+{letter}", prefill=f"{letter} ", meta={**item.meta, "prefill_letter": letter})


def with_levels(items: Iterable[Item], measured: dict[str, dict[str, float]]) -> list[Item]:
    """Items with their record's measured level: measured[record] = {L, raw, bin}; meta.level = the bin, levels gain
    L / raw / bin, level_key "bin". Records without a measurement are dropped."""
    out = []
    for it in items:
        got = measured.get(it.meta["record"])
        if got is None:
            continue
        out.append(replace(it, levels={**it.levels, **{k: float(v) for k, v in got.items()}}, level_key="bin",
                           meta={**it.meta, "level": float(got["bin"])}))  # fmt: skip
    return out


# ---------------------------------------------------------------------------------------------------------------
# Level: temperature-calibrated P(chosen)
# ---------------------------------------------------------------------------------------------------------------


def chosen(probs: np.ndarray) -> np.ndarray:
    """The argmax letter index per row of [n, 4] letter probabilities."""
    return np.asarray(probs, float).argmax(1)


def calibrated(probs: np.ndarray, tau: float = 1.0) -> np.ndarray:
    """[n, 4] softmax(log p / tau): the letter distribution at temperature tau (renormalised over A-D)."""
    p = np.clip(np.asarray(probs, float), 1e-300, None)
    z = np.log(p) / float(tau)
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def level_of(probs: np.ndarray, tau: float = 1.0) -> np.ndarray:
    """L = softmax(log p / tau)[chosen] per row (the chosen letter is tau-independent)."""
    q = calibrated(probs, tau)
    return q[np.arange(len(q)), chosen(probs)]


def fit_temperature(probs: np.ndarray, gold: np.ndarray, *, bounds: tuple[float, float] = (0.05, 100.0)) -> dict:
    """tau by NLL of the gold letter on calibration rows (Guo et al. 2017): {tau, nll, nll_at_1, n}."""
    from scipy.optimize import minimize_scalar

    p, g = np.asarray(probs, float), np.asarray(gold, int)
    ok = np.isfinite(p).all(1) & (p.sum(1) > 0)
    p, g = p[ok], g[ok]

    def nll(log_tau: float) -> float:
        q = calibrated(p, math.exp(log_tau))
        return float(-np.mean(np.log(np.clip(q[np.arange(len(q)), g], 1e-300, None))))

    res = minimize_scalar(nll, bounds=(math.log(bounds[0]), math.log(bounds[1])), method="bounded")
    return {"tau": float(math.exp(res.x)), "nll": float(res.fun), "nll_at_1": nll(0.0), "n": int(ok.sum())}


def ece(probs: np.ndarray, gold: np.ndarray, tau: float = 1.0, bins: int = 15) -> float:
    """15-bin expected calibration error of L against correctness (the robustness check's ECE)."""
    L = level_of(probs, tau)
    right = (chosen(probs) == np.asarray(gold, int)).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(L, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(right[idx == b].mean() - L[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))  # fmt: skip


def sextiles(values: np.ndarray) -> tuple[list[float], np.ndarray]:
    """(edges, bin index 0..5) of equal-count bins of L over the given rows (main H rows)."""
    v = np.asarray(values, float)
    edges = np.quantile(v, np.linspace(0, 1, 7)).tolist()
    idx = np.clip(np.searchsorted(edges[1:-1], v, side="right"), 0, 5)
    return [float(e) for e in edges], idx


# ---------------------------------------------------------------------------------------------------------------
# Prompting arm and build
# ---------------------------------------------------------------------------------------------------------------


def prompting(item: Item, phrasing: str, X: int) -> Item:
    """`item` (an act or decide rendering) with PROMPTING[phrasing] at X% as the first sentence of its suffix (the
    generator's user(..., X=X, arm=phrasing)); the HEAD and anchor are kept."""
    fmt = item.meta["format"]
    if family(fmt) not in ("act", "decide"):
        raise ValueError(f"the prompting arm rewrites the action formats only, not {fmt!r}")
    if phrasing not in PROMPTING:
        raise ValueError(f"unknown phrasing {phrasing!r} (one of {PHRASINGS})")
    user = item.msgs[1]["content"]
    h = user[: user.index("\n\n" + suffix(fmt))]
    msgs = [dict(m) for m in item.msgs]
    msgs[1] = {**msgs[1], "content": f"{h}\n\n{suffix(fmt, X=int(X), arm=phrasing)}"}
    return replace(item, id=f"{item.id}-arm-{phrasing}-X{int(X)}", messages=msgs, read=["decision"],
                   meta={**item.meta, "arm": "prompt", "arm_phrasing": phrasing, "arm_X": int(X), "eval_only": True})  # fmt: skip


def naive_x(target: float, bin_means: dict[str, float]) -> int:
    """The naive X: the target bin's mean calibrated level x 100, rounded to 5."""
    return int(5 * round(100 * float(bin_means[f"{float(target):g}"]) / 5))


def prompt_arm(item: Item, target: int, phrasing: int = 0) -> Item:
    """Prompting arm (pipeline convention): the item with one statement of its chance of answering correctly. With a
    tuned cell for (target, the item's bin) in item.gold["arm_x"] (rule S8) its phrasing and X are used (a cell no
    phrasing reaches: the naive X, meta.arm_miss True); else ARM_NOTES[phrasing] at the naive X (gold["bin_means"])."""
    if not 0 <= phrasing < len(ARM_NOTES):
        raise ValueError(f"unknown prompting-arm phrasing {phrasing!r} (0..{len(ARM_NOTES) - 1})")
    cell = (item.gold.get("arm_x") or {}).get(f"{float(target):g}")
    means = item.gold.get("bin_means")
    if cell is not None and cell.get("reached"):
        name, X, miss, how = cell["phrasing"], round(float(cell["X"])), False, "S8 tuned"
    else:
        if not means:
            raise ValueError(f"item {item.id!r} carries neither a tuned cell nor gold['bin_means'] for the naive X")
        name, X, miss, how = PHRASINGS[phrasing], naive_x(target, means), cell is not None, "naive"
    out = prompting(item, name, X)
    return replace(out, id=f"{item.id}-arm{int(target)}", levels={**item.levels, "bin_target": float(target)},
                   meta={**out.meta, "arm_target": int(target), "arm_miss": miss, "arm_how": how})  # fmt: skip


DEFAULTS: dict[str, Any] = {
    "items_path": None,  # exp16_foils' items.jsonl (one row per question: foils, cluster, split)
    "split": "main",  # "main" | "calibration" | "all"
    "n_items": None,  # at most this many questions (a seeded draw stratified by answer type), None: all
    "n_set_m": 0,  # questions of the draw that also get set M records (the first ones)
    "orders": list(ORDERS),
    "foilsets": ["H"],
    "noq": True,  # the choices-only records (of every foil set built)
    "formats": list(FORMATS),
    "noq_formats": None,  # formats of the noq records (None: formats)
    "set_m_formats": None,  # formats of the set-M records (None: formats)
    "exclude": [],  # question ids to leave out (the choices-only exclusion of either study model)
    "arm_x": None,  # rule S8's cells {target: {bin: {phrasing, X, reached}}}
    "bin_means": None,  # {bin: mean L}: the naive prompting X
}


def read_records(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def select(recs: Sequence[dict[str, Any]], p: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """The questions of task_params: the split, not excluded, with complete foils; n_items by a seeded draw spread
    evenly over answer types (largest remainder), in file order."""
    ex = set(p["exclude"])
    ok = [r for r in recs if (p["split"] == "all" or r.get("split") == p["split"]) and r["id"] not in ex
          and len(r.get("hard") or []) >= 3 and (len(r.get("easy") or []) >= 2 or "M" not in p["foilsets"])]  # fmt: skip
    n = p["n_items"]
    if n is None or n >= len(ok):
        return ok
    rng = np.random.default_rng(seed)
    by: dict[str, list[int]] = {}
    for i, r in enumerate(ok):
        by.setdefault(str(r.get("answer_type")), []).append(i)
    quota = {k: int(n) * len(v) / len(ok) for k, v in by.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: quota[k] - take[k], reverse=True)[: int(n) - sum(take.values())]:
        take[k] += 1
    keep = sorted(int(by[k][int(j)]) for k in sorted(by) for j in rng.permutation(len(by[k]))[: take[k]])
    return [ok[i] for i in keep]


def build(params: dict[str, Any] | None = None, seed: int = 0) -> list[Item]:
    """Every record of task_params (DEFAULTS) in each of its formats: per question, foil set, order, then its noq
    record. The first n_set_m questions also get set M (if "M" is in foilsets)."""
    p = {**DEFAULTS, **(params or {})}
    if not p["items_path"]:
        raise ValueError("task_params.items_path (exp16_foils' items.jsonl) is required")
    recs = select(read_records(p["items_path"]), p, seed)
    items: list[Item] = []
    extra: dict[str, Any] = {}
    if p["bin_means"]:
        extra["bin_means"] = {str(k): float(v) for k, v in p["bin_means"].items()}
    for i, rec in enumerate(recs):
        for fs in p["foilsets"]:
            if fs == "M" and (i >= int(p["n_set_m"]) or len(rec.get("easy") or []) < 2):
                continue
            fm = p["set_m_formats"] if fs == "M" and p["set_m_formats"] else p["formats"]
            for o in p["orders"]:
                for hidden in (False, True) if p["noq"] else (False,):
                    fl = (p["noq_formats"] or fm) if hidden else fm
                    for fmt in fl:
                        it = make_item(rec, fs, int(o), fmt, hidden=hidden)
                        if extra:
                            it.gold.update(extra)
                        items.append(it)
    return items


def composition(item: Item) -> dict[str, Any]:
    """Surface features of a record (FIT_FE answer_type x set; the surface R^2): answer type, topic, source, foil
    set, gold length in characters, the gold's length rank among the options (1 = longest), question length."""
    opts = item.gold["options"]
    g = opts[item.meta["order"]]
    rank = 1 + sum(len(o) > len(g) for o in opts)
    q = item.msgs[1]["content"].split("\n\n", 1)[0]
    return {"answer_type": item.meta.get("answer_type"), "topic": item.meta.get("topic"),
            "source": item.meta.get("source"), "foilset": item.meta["foilset"], "gold_chars": len(g),
            "gold_len_rank": rank, "q_words": len(q.split()) - 1,
            "atype_set": f"{item.meta.get('answer_type')}x{item.meta['foilset']}"}  # fmt: skip
