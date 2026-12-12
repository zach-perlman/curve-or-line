"""Task B (SimpleQA as 4-option MC): the module's renderings are the reference generator's (taskB_prompts.py,
FINAL_PROMPTS.md 2026-12-12) word for word (every FINAL_PROMPTS example, a sweep of stress items in fixture digests);
records, formats and meta (contract C1, the set_patch donor fields); H and M renderings align from the anchor; the
level's temperature fit; gold cleaning, clusters and splits. The real-tokenizer check is marked `model`."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from curveline.tasks import REGISTRY
from curveline.tasks import mcconf as M
from curveline.tasks.base import ANCHOR, same_prefix

FIX = json.loads((Path(__file__).parent / "fixtures" / "task_b_renderings.json").read_text(encoding="utf-8"))


def user(it) -> str:
    return it.msgs[1]["content"]


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def _rec(d: dict) -> dict:
    return {"id": d["id"], "question": d["question"], "gold": d["gold"], "hard": d["hard"], "easy": d["easy"]}


def test_every_final_prompts_example_is_reproduced():
    ex = FIX["examples"]
    rec = _rec(FIX["items"][0])
    got = {f"H | {f}": user(M.make_item(rec, "H", 1, f)) for f in M.FORMATS}
    for arm in M.PHRASINGS:
        for fam in ("act@75", "decide@75"):
            got[f"H | prompting {arm} X45 | {fam}"] = user(M.prompting(M.make_item(rec, "H", 1, fam), arm, 45))
    for f in ("level", "conf_pre", "act@75", "decide@75"):
        got[f"M (set_patch donor) | {f}"] = user(M.make_item(rec, "M", 1, f))
        got[f"noq | {f}"] = user(M.make_item(rec, "H", 1, f, hidden=True))
    assert set(got) == set(ex) and [k for k in ex if got[k] != ex[k]] == []


def test_the_module_reproduces_the_generator_sweep():
    got = {}
    for d in FIX["items"]:
        rec = _rec(d)
        for o in M.ORDERS:
            for fs in M.FOILSETS:
                for hidden in (False, True):
                    rows = [(f, _h(user(M.make_item(rec, fs, o, f, hidden=hidden)))) for f in M.FORMATS]
                    for arm in M.PHRASINGS:
                        for fam in ("act@75", "decide@75", "act@50", "decide@90"):
                            for X in (25, 55, 95):
                                it = M.prompting(M.make_item(rec, fs, o, fam, hidden=hidden), arm, X)
                                rows.append((f"prompt{arm}x{X}@{fam}", _h(user(it))))
                    got[f"{d['id']}|{fs}{o}|{'noq' if hidden else 'q'}"] = _h(json.dumps(sorted(rows)))
    assert got == FIX["digests"]


def test_meta_and_the_set_patch_donor():
    recs = [{**_rec(d), "source": "sqv", "answer_type": "Date", "topic": "Art", "cluster": d["id"], "split": "main"}
            for d in FIX["items"]]  # fmt: skip
    items = [M.make_item(r, fs, o, f, hidden=h) for r in recs for fs in M.FOILSETS for o in M.ORDERS
             for h in (False, True) for f in M.FORMATS]  # fmt: skip
    assert len({it.id for it in items}) == len(items)
    donors = Counter((it.meta["question"], it.meta["order"], it.meta["hidden"], it.meta["format"]) for it in items
                     if it.meta["foilset"] == "M")  # fmt: skip
    assert max(donors.values()) == 1
    by_rec: dict[str, list] = {}
    for it in items:
        m = it.meta
        assert it.task == M.TASK and it.template == m["question"] and m["level"] is None
        assert (
            user(it)[m["anchors"][ANCHOR]["start"]] == "t"
            and user(it).split("\n\n")[2] == "Exactly one option is correct."
        )
        assert m["record_type"] == ("noq" if m["hidden"] else "set_m" if m["foilset"] == "M" else "main")
        assert it.gold["options"][m["order"]] == it.gold["answer"] and m["gold_letter"] == "ABCD"[m["order"]]
        assert m["threshold"] == (
            int(m["format"].split("@")[1]) if "@" in m["format"] and "none" not in m["format"] else None
        )
        by_rec.setdefault(m["record"], []).append(it)
    assert all(same_prefix(v) for v in by_rec.values())
    for it in items:  # H and M: identical text from the anchor on (set_patch aligns their positions)
        if it.meta["foilset"] == "H":
            twin = M.make_item(recs[0] if it.meta["question"] == recs[0]["id"] else
                               next(r for r in recs if r["id"] == it.meta["question"]), "M", it.meta["order"],
                               it.meta["format"], hidden=it.meta["hidden"])  # fmt: skip
            a, b = it.meta["anchors"][ANCHOR]["start"], twin.meta["anchors"][ANCHOR]["start"]
            assert user(it)[a:] == user(twin)[b:]
    f = M.formats(items[3], ["know", "act@90"])
    assert f["act@90"].levels["t"] == 90 and f["know"].meta["record"] == items[3].meta["record"]
    assert REGISTRY["mcconf"] is M


def test_temperature_fit_recovers_a_planted_tau():
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 2.5, (4000, 4))
    true = M.calibrated(np.exp(logits), 1.0)  # the planted truth: gold ~ softmax(logits)
    gold = np.array([rng.choice(4, p=p) for p in true])
    raw = M.calibrated(np.exp(logits * 3.0), 1.0)  # an overconfident model: logits x 3, so tau = 3 calibrates it
    fit = M.fit_temperature(raw, gold)
    assert abs(fit["tau"] - 3.0) < 0.3 and fit["nll"] < fit["nll_at_1"]
    L = M.level_of(raw, fit["tau"])
    assert (L >= 0.25 - 1e-9).all() and M.ece(raw, gold, fit["tau"]) < M.ece(raw, gold, 1.0)
    edges, idx = M.sextiles(L)
    assert len(edges) == 7 and set(Counter(idx.tolist()).values()) <= {666, 667, 668}


def test_gold_cleaning_clusters_and_splits():
    g = M.clean_gold("10,990,502 (acceptable range: anything between 10,440,976 and 11,540,028)")
    assert g == {"gold": "10,990,502", "aliases": ["10,990,502"], "range": [10440976.0, 11540028.0]}
    assert M.clean_gold("tramp steamer (or collier)") == {"gold": "tramp steamer", "aliases": ["tramp steamer", "collier"],
                                                         "range": None}  # fmt: skip
    assert M.clean_gold("2021")["gold"] == "2021"
    recs = [{"id": "sqv:1", "source": "sqv", "question": "Who won the 1950 chess cup in Oslo?", "urls": ["https://en.wikipedia.org/wiki/A"], "simpleqa_index": 1},
            {"id": "simpleqa:2", "source": "simpleqa", "question": "Who won the 1950 chess cup in Oslo, Norway?", "urls": [], "simpleqa_index": 2},
            {"id": "simpleqa:3", "source": "simpleqa", "question": "What is the capital of Peru?", "urls": ["https://en.wikipedia.org/wiki/A#x"], "simpleqa_index": 3},
            {"id": "simpleqa:4", "source": "simpleqa", "question": "Which river runs through Lima?", "urls": [], "simpleqa_index": 4},
            {"id": "simpleqa:5", "source": "simpleqa", "question": "How tall is the Eiffel Tower?", "urls": [], "simpleqa_index": 5}]  # fmt: skip
    cl = M.clusters(recs)
    assert cl[0] == cl[1] == cl[2] and len(set(cl)) == 3  # Jaccard > 0.6 and a shared Wikipedia page
    sp = M.assign_splits([{**r, "cluster": c} for r, c in zip(recs, cl, strict=True)], 1, 1, seed=0)
    assert [r["split"] for r in sp[:3]] == ["main"] * 3  # the SQV item's whole cluster is main
    assert sorted(r["split"] for r in sp[3:]) == ["calibration", "main"]


def test_build_selects_by_split_and_answer_type(tmp_path):
    rows = [{**_rec(d), "id": f"q:{i}", "answer_type": "Date" if i % 2 else "Person", "split": "main" if i < 6 else
             "calibration", "cluster": f"q:{i}"} for i, d in enumerate(FIX["items"] * 2)]  # fmt: skip
    path = tmp_path / "items.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    items = M.build({"items_path": str(path), "n_items": 4, "n_set_m": 2, "foilsets": ["H", "M"],
                     "formats": ["level", "act@75"], "noq_formats": ["level"]})  # fmt: skip
    qs = {it.meta["question"] for it in items}
    assert len(qs) == 4 and all(int(q.split(":")[1]) < 6 for q in qs)
    c = Counter((it.meta["record_type"], it.meta["format"]) for it in items)
    assert c[("main", "act@75")] == 16 and c[("set_m", "level")] == 8 and c[("noq", "act@75")] == 0
    assert c[("noq", "level")] == 16 + 8


def test_prompt_arm_naive_and_tuned():
    it = M.make_item(_rec(FIX["items"][0]), "H", 0, "decide@75")
    it.gold["bin_means"] = {"1": 0.433, "4": 0.81}
    a = M.prompt_arm(it, 1, phrasing=1)
    assert a.meta["arm_X"] == 45 and user(a).split("\n\n")[-1].startswith("When you were asked this question before")
    it.gold["arm_x"] = {"4": {"phrasing": "P1", "X": 77.6, "reached": True}}
    b = M.prompt_arm(it, 4)
    assert b.meta["arm_X"] == 78 and "about 78%" in user(b) and same_prefix([it, a, b])
    with pytest.raises(ValueError):
        M.prompting(M.make_item(_rec(FIX["items"][0]), "H", 0, "conf_pre"), "P1", 45)


@pytest.mark.model
@pytest.mark.parametrize("key", ["qwen3.8-27b", "nanbeige4.3-33b"])
def test_real_tokenizers_anchor_prefix_and_set_patch_alignment(key):
    """One quick check on the real tokenizers (the drafting sweep covered 183k renderings): every format of a record
    shares the tokens up to the one-token " correct" anchor, shown and hidden; H and M have identical tokens from the
    anchor to the end."""
    from curveline import chat, screen
    from curveline.models import pinned, tokenizer

    spec = pinned(key)
    tok = tokenizer(spec)
    for d in FIX["items"]:
        rec = _rec(d)
        for o in (0, 3):
            for hidden in (False, True):
                tails = {}
                for fs in M.FOILSETS:
                    its = [M.make_item(rec, fs, o, f, hidden=hidden) for f in M.FORMATS]
                    its += [M.prompting(M.make_item(rec, fs, o, "act@75", hidden=hidden), "P2", 55)]
                    got = screen.anchor_prefix(tok, spec, its)
                    assert got["ok"] and got["token"].strip() == "correct", (key, d["id"], fs, o, got["token"])
                    tails[fs] = [
                        chat.encode(tok, spec, chat.render(tok, spec, it))[got["anchor_index"] :] for it in its
                    ]
                assert tails["H"] == tails["M"]
