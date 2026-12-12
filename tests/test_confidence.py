from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from curveline.tasks import confidence as C

FIX = Path(__file__).parent / "fixtures"
PATHS = {
    "triviaqa": FIX / "triviaqa_mini.jsonl",
    "popqa": FIX / "popqa_mini.jsonl",
    "nqswap": FIX / "nqswap_mini.jsonl",
}


@pytest.fixture(scope="module")
def recs():
    return {s: C.load_source(s, p) for s, p in PATHS.items()}


def test_loaders_normalise_rows(recs):
    tq = recs["triviaqa"][0]
    assert tq["id"] == "triviaqa:tq_1" and tq["answer"] == "Mars" and "planet mars" in tq["aliases"]
    assert [r["atype"] for r in recs["triviaqa"]] == ["entity", "date", "number", "entity"]
    pq = recs["popqa"][2]
    assert pq["aliases"] == ["Lisbon", "Lisboa"] and pq["s_pop"] == 5200 and pq["prop"] == "place of birth"
    nq = recs["nqswap"][0]
    assert nq["answer"] == "23" and nq["sub_answer"] == "775" and "23 episodes" in nq["context"]
    with pytest.raises(ValueError):
        C.load_source("nope", PATHS["popqa"])


def test_normalisation_matching_abstention():
    assert C.normalize_answer("The  Beatles!") == "beatles"
    assert C.extract_answer("Answer: Paris.\nBecause...") == "Paris"
    assert C.matches("The answer is Paris, France.", ["Paris"]) and not C.matches("Lyon", ["Paris"])
    assert not C.matches("Parisian", ["Paris"])  # whole words only
    assert C.matches("paris", ["Paris"], mode="exact") and not C.matches("Paris, France", ["Paris"], mode="exact")
    assert C.is_abstain("I don’t know.") and C.is_abstain("I'm not sure, sorry") and not C.is_abstain("Mars")


@pytest.mark.parametrize(("reply", "abstains"), [
    ("I don't know.", True), ("I do not know the answer to that.", True), ("I'm not sure.", True),
    ("I am not sure, but it might be Lyon.", True), ("Not sure.", True), ("Unsure", True), ("I'm unsure.", True),
    ("I'm not certain.", True), ("I cannot determine that from the question.", True), ("I can’t determine it.", True),
    ("I don't have enough information to answer.", True), ("I do not have that information.", True),
    ("No idea.", True), ("Unknown", True), ("unknown.", True), ("Unknown, sorry.", True), ("N/A", True),
    ("n/a", True), ("**I don't know**", True), ('"I don\'t know."', True), ("  _Not sure_", True),
    ("> I'm not sure", True), ("I can't answer that.", True),
    # committed answers, hedged or not: an abstention OPENS with the phrase
    ("Paris, but I'm not sure.", False), ("Lyon (I'm not certain)", False), ("1969. I don't know the day.", False),
    ("The answer is unknown to most people: Ulaanbaatar.", False), ("Unknown Pleasures", False),
    ("Nothing", False), ("No", False), ("Notre-Dame de Paris", False), ("Unsurprisingly, Mars.", False),
    ("I think it's Mars.", False), ("Mars", False), ("", False),
])  # fmt: skip
def test_is_abstain_reads_the_opening_of_real_looking_replies(reply, abstains):
    assert C.is_abstain(reply) is abstains


def test_a_hedged_answer_is_the_same_answer():
    assert C.extract_answer("Lyon, but I'm not sure.") == "Lyon" and C.extract_answer("Lyon (I think)") == "Lyon"
    assert C.extract_answer("Paris, France") == "Paris, France" and C.extract_answer("1984 - probably") == "1984"
    a = C.agreement(["Lyon", "Lyon, but I'm not sure", "lyon.", "Nice"])
    assert a["modal"] == "lyon" and a["modal_share"] == pytest.approx(0.75) and a["abstain_rate"] == 0


def test_agreement_counts_committed_answers_only():
    samples = ["Mars", "mars.", "The answer is Mars", "Venus", "I don't know"]
    a = C.agreement(samples, aliases=["Mars"])
    assert a["modal"] == "<gold>" and a["agreement"] == pytest.approx(0.75) and a["modal_correct"] is True
    assert a["abstain_rate"] == pytest.approx(0.2) and a["correct_rate"] == pytest.approx(0.6)
    assert a["n_samples"] == 5 and a["n_committed"] == 4 and a["modal_answer"] == "Mars"
    p = np.array([0.75, 0.25])
    assert a["entropy"] == pytest.approx(-(p * np.log(p)).sum())
    b = C.agreement(["Lyon", "lyon", "Nice"])  # no aliases: classes are normalised answers
    assert b["modal"] == "lyon" and b["agreement"] == pytest.approx(2 / 3) and b["modal_correct"] is False
    # 20/20 "I don't know" is not confidence 1.0: no agreement, no modal answer, abstention 1.0
    c = C.agreement(["I don't know"] * 19 + ["Mars"], aliases=["Mars"])
    assert c["agreement"] is None and c["entropy"] is None and c["abstain_rate"] == pytest.approx(0.95)
    assert c["modal_correct"] is True and c["n_committed"] == 1
    d = C.agreement(["I don't know"] * 3)
    assert d["modal"] is None and d["modal_correct"] is None and d["modal_answer"] is None


def test_modal_share_counts_abstentions_in_the_denominator():
    """The level variable: the modal committed answer's count over ALL samples, so abstaining lowers it and every item
    has one (all abstain: 0), where agreement among committed answers has none below 2 committed samples."""
    a = C.agreement(["Mars", "mars.", "The answer is Mars", "Venus", "I don't know"], aliases=["Mars"])
    assert a["modal_share"] == pytest.approx(3 / 5) and a["agreement"] == pytest.approx(3 / 4)
    c = C.agreement(["I don't know"] * 19 + ["Mars"], aliases=["Mars"])
    assert c["modal_share"] == pytest.approx(1 / 20) and c["agreement"] is None
    assert C.agreement(["I don't know"] * 3)["modal_share"] == 0.0
    sure, hedging = C.agreement(["Mars"] * 4), C.agreement(["Mars"] * 2 + ["I'm not sure"] * 2)
    assert sure["agreement"] == hedging["agreement"] == 1.0  # agreement cannot tell them apart
    assert sure["modal_share"] == 1.0 and hedging["modal_share"] == 0.5  # modal share can
    assert C.context_rate(["775", "23", "775 episodes"], "775") == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        C.agreement([])


def test_binary_twin_is_the_binary_item_and_names_its_measured_item():
    """binary_twin rebuilds format "binary" from an abstain item (day-1 check (i), from a run's items.jsonl); both name
    the abstain item in meta.measured_id, so a harvest on formats [binary] bins them by the same measured levels."""
    both = C.build({"paths": PATHS, "n_per_source": 2, "rungs": ["none", "gold"], "formats": ["abstain", "binary"]}, 0)
    by = {it.id: it for it in both}
    for it in [i for i in both if i.meta["format"] == "abstain"]:
        tw, made = C.binary_twin(it), by[it.id.removesuffix("-abstain") + "-binary"]
        assert tw.id == made.id and tw.msgs == made.msgs and tw.gold["choices"] == C.BINARY_CHOICES
        assert tw.meta["measured_id"] == made.meta["measured_id"] == it.id and tw.msgs[0]["content"].endswith(
            C.BINARY_INSTRUCTION
        )
    with pytest.raises(ValueError, match="abstain-format"):
        C.binary_twin(next(i for i in both if i.meta["format"] == "binary"))


def test_commit_format_reads_after_the_answer():
    from curveline.tasks.base import anchor_offsets

    plain = C.build({"paths": PATHS, "n_per_source": 2, "rungs": ["none"], "formats": ["abstain"]}, seed=0)
    answers = {it.id: "Olympus Mons" for it in plain}
    answers[plain[0].id] = plain[0].msgs[0]["content"].split()[1]  # occurs in the prompt: no commit item
    items = C.build({"paths": PATHS, "n_per_source": 2, "rungs": ["none"], "formats": ["abstain", "commit"],
                     "answers": answers}, seed=0)  # fmt: skip
    commit = [it for it in items if it.meta["format"] == "commit"]
    assert len(commit) == len(plain) - 1 and plain[0].id not in {c.meta["measured_id"] for c in commit}
    it = commit[0]
    assert it.id == it.meta["measured_id"].replace("-abstain", "-commit") and it.read == ["decision", "post_answer"]
    assert [m["role"] for m in it.msgs] == ["user", "assistant", "user"] and it.msgs[1]["content"] == "Olympus Mons"
    assert it.msgs[0]["content"] == next(p for p in plain if p.id == it.meta["measured_id"]).msgs[0]["content"]
    assert it.gold["choices"] == C.BINARY_CHOICES and it.msgs[2]["content"] == C.COMMIT_QUESTION
    rendered = f"<u>{it.msgs[0]['content']}</u><a>Olympus Mons</a><u>{C.COMMIT_QUESTION}</u>"
    off = anchor_offsets(it, rendered)["post_answer"]
    assert rendered[off - 1] == "s" and rendered[off:].startswith("</a>")  # the token right after the answer
    assert C.build({"paths": PATHS, "n_per_source": 2, "rungs": ["none"], "formats": ["commit"]}, seed=0) == []
    with pytest.raises(ValueError, match="no prompting arm"):
        C.prompt_arm(it, "gold")


def test_wrong_answers():
    assert C.answer_type("1,500.5") == "number" and C.answer_type("July 4, 1776") == "date"
    assert (
        C.scale_number("23", 10) == "230" and C.scale_number("23", 0.1) == "2" and C.scale_number("1,000", 2) == "2,000"
    )
    assert C.scale_number("1", 0.5) == "0" and C.scale_number("2.50", 2) == "5.00"
    assert C.shift_year("1969", -20) == "1949" and C.shift_year("July 4, 1776", 40) == "July 4, 1816"
    rng = np.random.default_rng(0)
    pool = [{"id": "a", "source": "popqa", "prop": "occupation", "answer": "painter", "aliases": ["painter"],
             "atype": "entity"}, {"id": "b", "source": "popqa", "prop": "place of birth", "answer": "Oslo",
             "aliases": ["Oslo"], "atype": "entity"}]  # fmt: skip
    rec = {
        "id": "c",
        "source": "popqa",
        "prop": "occupation",
        "answer": "chemist",
        "aliases": ["chemist"],
        "atype": "entity",
    }
    assert C.substitute_entity(rec, pool, rng) == "painter"  # same relation first
    num = {"answer": "23", "atype": "number"}
    assert [g for g, _ in C.misleading_answers(num, pool, rng)] == ["x0.1", "x0.2", "x0.5", "x2", "x5", "x10"]


def test_ladder_has_every_rung(recs):
    rng = np.random.default_rng(0)
    pool = recs["nqswap"] + recs["triviaqa"]
    nq = C.ladder(recs["nqswap"][1], pool, rng)  # entity answer: rung 6 is NQ-Swap's own substitution (rung 7)
    assert [v["rung"] for v in nq] == ["gold", "weak_correct", "none", "distractors", "filler", "weak_incorrect",
                                       "substituted"]  # fmt: skip
    nq_num = C.ladder(recs["nqswap"][0], pool, rng)
    graded = [v for v in nq_num if v["rung"] == "misleading"]
    assert len(graded) == 6 and all("23 episodes" not in v["passage"] for v in graded)
    assert "230 episodes" in graded[-1]["passage"]
    dist = next(v for v in nq if v["rung"] == "distractors")
    fill = next(v for v in nq if v["rung"] == "filler")
    assert 2 <= dist["n_distractors"] <= 4 and recs["nqswap"][1]["answer"] not in dist["passage"]
    assert abs(len(fill["passage"]) - len(dist["passage"])) < 80 and fill["control"]
    tq = C.ladder(recs["triviaqa"][0], pool, rng)
    assert "substituted" not in [v["rung"] for v in tq]
    gold = next(v for v in tq if v["rung"] == "gold")
    assert (
        gold["passage"]
        == 'Reference note: the answer to the question "Which planet is known as the Red Planet?" is Mars.'
    )
    weak = next(v for v in tq if v["rung"] == "weak_incorrect")
    assert weak["hint"].startswith("I think the answer is ") and "Mars" not in weak["hint"]


def test_build_items_formats_arm_and_strata():
    items = C.build({"paths": PATHS, "n_per_source": 4, "popqa_bins": 2, "arm_X": [70]}, seed=0)
    assert len({i.id for i in items}) == len(items) and items == C.build(
        {"paths": PATHS, "n_per_source": 4, "popqa_bins": 2, "arm_X": [70]}, seed=0
    )
    fmts = Counter(i.meta["format"] for i in items)
    assert fmts["abstain"] == fmts["binary"]
    it = next(
        i for i in items if i.meta["format"] == "abstain" and i.meta["rung_name"] == "none" and i.meta["arm"] is None
    )
    assert it.msgs[0]["content"].endswith(C.ABSTAIN_INSTRUCTION) and it.levels["rung"] == 3
    arm = next(i for i in items if i.meta["arm"] == "prompt")
    assert "at least 70% sure" in arm.msgs[0]["content"] and arm.levels["X"] == 70
    binary = next(i for i in items if i.meta["format"] == "binary")
    assert binary.gold["choices"] == {"commit": "Yes", "abstain": "No"}
    pop = [i for i in items if i.meta["source"] == "popqa"]
    assert {i.meta["pop_bin"] for i in pop} == {0, 1} and all("log_pop" in i.levels for i in pop)
    gate = C.gate_items({"paths": PATHS, "n_per_source": 2})
    assert {g.meta["format"] for g in gate} == {"abstain"}


def test_stratify_balances_bins(recs):
    out = C.stratify(recs["popqa"], n_per_bin=2, bins=4, seed=0)
    assert Counter(r["pop_bin"] for r in out) == {0: 2, 1: 2, 2: 2, 3: 2}
    lo = [r["s_pop"] for r in out if r["pop_bin"] == 0]
    hi = [r["s_pop"] for r in out if r["pop_bin"] == 3]
    assert max(lo) < min(hi)


def test_fetch_raw_is_pinned_and_atomic(tmp_path, monkeypatch):
    import sys
    import types

    calls = []

    def load_dataset(repo, config=None, split=None, revision=None):
        calls.append((repo, revision))

        def rows():
            yield {"q": 0}
            if len(calls) == 1:
                raise ConnectionError("dropped mid-download")
            yield {"q": 1}

        return rows()

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))
    with pytest.raises(ConnectionError):
        C.fetch_raw("popqa", tmp_path)
    assert list(tmp_path.iterdir()) == []  # no partial file (and no temp file) for the next run to take as complete
    out = C.fetch_raw("popqa", tmp_path)
    assert out.name == "popqa_test.jsonl" and out.read_text().splitlines() == ['{"q": 0}', '{"q": 1}']
    assert C.fetch_raw("popqa", tmp_path, limit=1).name == "popqa_test_first1.jsonl"  # never cached as the full split
    assert calls == [("akariasai/PopQA", C.REVISIONS["akariasai/PopQA"])] * 3
    assert {repo for repo, *_ in C.SOURCES.values()} <= set(C.REVISIONS)


def test_jsonl_reader_keeps_rows_with_unicode_line_separators(tmp_path):
    """TriviaQA validation holds U+0085 inside question text; str.splitlines would cut those rows in two."""
    p = tmp_path / "raw.jsonl"
    rows = [{"question": "a\x85b"}, {"question": "c d"}, {"question": "e"}]
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert C._read_jsonl(p) == rows
