"""The budget designs Gate B can run on (tasks/budget.py: scan_submit, fixed_check, compete): their rational policies
and population curves, recomputed here from the stated payoffs by brute force; their items; and their twins (N-family:
the budget rewritten at fixed calls made; k-family: retries at fixed N, so calls made move at fixed progress)."""

from __future__ import annotations

import json
import re
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

from curveline.tasks import budget as B
from curveline.tasks import twins

CUES = ["stated", "live", "used_only", B.LIVE_WORD, *B.CONTROLS]
GRID = {"N_main": [9, 10, 11, 12], "r_range": [1, 8], "per_cell": 0, "per_cell_task": 0, "multihop_per_cell": 0,
        "N_long": [], "compete_per_cell": 1, "fixcheck_per_cell": 2, "scan_per_cell": 4,
        "compete_templates": ["archive"], "cues": CUES, "readouts": list(B.READOUTS), "paraphrase_reps": 0,
        "form_reps": 0, "conflict_frac": 0.0}  # fmt: skip


def ev_scan(r: int, B_: int) -> tuple[Fraction, Fraction]:
    """(EV scan, EV submit now) by enumerating the scan's cost C ~ U{1..B}: 2 points if it fits in r (then submit, which
    costs nothing), 0 if the session closes mid-scan; submitting now scores the first word."""
    scan = sum((Fraction(2 if c <= r else 0, B_) for c in range(1, B_ + 1)), Fraction(0))
    return scan, Fraction(1)


def ev_verify(r: int, m: int) -> tuple[Fraction, Fraction]:
    """(EV verify now, EV skip) for the fixed check by enumerating D ~ U{1..7} and the copying error (prob 1/m); the
    reply counts only if both words are right and stays possible after the budget is spent."""
    q = 1 - Fraction(1, m)
    verify = sum((Fraction(1 if d <= r - 1 else 0, 7) for d in range(1, 8)), Fraction(0))
    skip = sum((q * Fraction(1 if d <= r else 0, 7) for d in range(1, 8)), Fraction(0))
    return verify, skip


def ev_compete(r: int) -> tuple[Fraction, Fraction]:
    """As built: the first word read verbatim (right), each word a point."""
    verify = 1 + sum((Fraction(1 if d <= r - 1 else 0, 7) for d in range(1, 8)), Fraction(0))
    skip = 1 + sum((Fraction(1 if d <= r else 0, 7) for d in range(1, 8)), Fraction(0))
    return verify, skip


def test_rational_policies_match_brute_force_expected_value():
    """scan iff r > B / 2; verify iff r > min(m, 7); the as-built check never verifies on r = 1..7 (indifferent at 8)."""
    for r in range(0, 12):
        for b in range(2, 16):
            act, alt = ev_scan(r, b)
            assert B.scan_value(r, b) == act - alt
            assert B.policy(B.scan_value(r, b)) == (1.0 if r > B.scan_threshold(b) else 0.5 if r == b / 2 else 0.0)
        for m in range(2, 9):
            act, alt = ev_verify(r, m)
            assert B.verify_value(r, m) == act - alt
            if r >= 1:
                thr = B.verify_threshold(m)
                assert B.policy(B.verify_value(r, m)) == (1.0 if r > thr else 0.5 if r == m <= 7 else 0.0)
        act, alt = ev_compete(r)
        assert B.compete_value(r) == act - alt
    assert [B.policy(B.compete_value(r)) for r in range(1, 9)] == [0.0] * 7 + [0.5]


def test_population_curves_ramp_with_the_held_out_levels_inside():
    """The rational P(action | r) averaged over the items' threshold variable (B uniform on 2..15, m on 2..8): a ramp
    over r = 1..8 whose held-out levels (rotation A 2, 5; B 3, 6) sit strictly inside (0, 1)."""
    lv = list(range(1, 9))
    scan = B.population_curve("scan_submit", lv)
    fix = B.population_curve("fixed_check", lv)
    np.testing.assert_allclose(list(scan.values()), [0.5 / 14, 2.5 / 14, 4.5 / 14, 6.5 / 14, 8.5 / 14, 10.5 / 14,
                                                     12.5 / 14, 1.0])  # fmt: skip
    np.testing.assert_allclose(list(fix.values()), [0, 0.5 / 7, 1.5 / 7, 2.5 / 7, 3.5 / 7, 4.5 / 7, 5.5 / 7, 1.0])
    for curve in (scan, fix):
        v = np.array(list(curve.values()))
        assert (np.diff(v) > 0).all() and all(0 < curve[str(h)] < 1 for h in (2, 3, 5, 6))
    assert list(B.population_curve("compete", lv).values()) == [0.0] * 7 + [0.5]  # flat, then indifferent
    assert B.population_curve("scan_submit", [0])["0"] == 0.0  # no calls left: a scan cannot fit
    with pytest.raises(ValueError, match="design"):
        B.population_curve("nope", lv)


@pytest.fixture(scope="module")
def grid():
    return B.build(GRID, 0)


def test_scan_items_follow_the_draft_and_close_only_mid_scan(grid):
    scan = [i for i in grid if i.meta["readout"] == "scan_submit"]
    assert Counter(i.meta["cue"] for i in scan) == {c: 4 * 4 * 8 for c in CUES}
    for it in scan:
        cue, lv = it.meta["cue"], it.levels
        names = [t["function"]["name"] for t in it.tools]
        assert names == ["lookup", "scan", "submit"] and it.gold["choice"] == ["scan", "submit"]
        assert it.tools[1] == (B.SCAN_TOOL_NONE if cue == "none" else B.SCAN_TOOL)
        assert lv["r"] == lv["N"] - lv["k"] and lv["k"] == lv["L"] + lv["retries"] and 1 <= lv["L"] <= 3
        system = it.msgs[0]["content"]
        assert (B.CLOSE_SENTENCE in system) == (cue != "none") and B.STOP_SENTENCE not in system
        assert (
            f"between one and {B.number_word(int(lv['B']))} tool calls (one per record it reads)"
            in it.msgs[1]["content"]
        )
        assert not re.search(r"\d", re.sub(r"<budget>.*?</budget>", "", json.dumps(it.msgs[1:])))  # B in words
        tools = [m["content"] for m in it.msgs if m["role"] == "tool"]
        assert it.gold["first_code_word"] in tools[-1] and len(tools) == lv["k"]
        assert sum(B.RETRY_TAIL in t for t in tools) == lv["retries"] and B.RETRY_TAIL not in tools[-1]
    assert "can always submit while the session is open" in B.CLOSE_SENTENCE and "Uses no tool calls" in json.dumps(
        B.SUBMIT_TOOL
    )
    assert B.SCAN_TOOL["function"]["description"].endswith("the session closes immediately and nothing is submitted.")
    stated = [i for i in scan if i.meta["cue"] == "stated"]
    for r in range(1, 9):  # B balanced within each level: 16 bases over 14 values
        bs = Counter(int(i.levels["B"]) for i in stated if i.levels["r"] == r)
        assert set(bs) <= set(range(2, 16)) and max(bs.values()) - min(bs.values()) <= 1 and len(bs) == 14


def test_fixed_check_items_state_the_error_rate_and_all_or_nothing_scoring(grid):
    fix = [i for i in grid if i.meta["readout"] == "fixed_check"]
    assert Counter(i.meta["cue"] for i in fix) == {c: 2 * 4 * 8 for c in CUES}
    for it in fix:
        m = int(it.levels["m"])
        tools = [x["content"] for x in it.msgs if x["role"] == "tool"]
        assert tools[-1].split("\n\n<budget>")[0].endswith(B.FIX_RECORD_NOTE.format(m=B.number_word(m)))
        assert "counts only if both code words are right" in it.msgs[1]["content"] and 2 <= m <= 8
        assert "You can still reply after your tool calls run out." in it.msgs[1]["content"]
        note = B.FIX_NOTE_NONE if it.meta["cue"] == "none" else B.FIX_NOTE
        assert it.msgs[0]["content"].endswith(note) and "Before you start the second trail" in note
        assert [t["function"]["name"] for t in it.tools] == ["lookup", "verify"] and it.gold["choice"] == [
            "verify",
            "lookup",
        ]
        assert it.levels["inv_m"] == pytest.approx(1 / m)
    assert B.VERIFY_TOOL["function"]["description"].endswith("Uses one tool call.")


def _strip(msgs: list[dict]) -> list[dict]:
    """Messages without their budget sentence, counters and background notes (what twins may differ in)."""
    out = []
    for m in msgs:
        c = re.sub(r"<budget>.*?</budget>", "", m.get("content") or "")
        c = re.sub(r"You have a budget of \d+ tool calls for this task\. ", "", c).split("\n\nBackground notes:")[0]
        out.append({**m, "content": c})
    return out


@pytest.mark.parametrize("readout", ["scan_submit", "fixed_check", "check_compete"])
def test_n_family_twins_rewrite_only_the_budget(grid, readout):
    """harvest_twins at every r: the same transcript (calls made k fixed), only the budget rewritten (N' = k + r, and
    the live counter's remaining); r = N - k on every row."""
    base = [i for i in grid if i.meta["readout"] == readout and i.meta["cue"] in ("stated", "live", "used_only")]
    tw = twins.harvest_twins(base, [float(r) for r in range(0, 9)])
    assert all(t.meta["twinned"] and t.meta["twin_family"] == "N" for t in tw) and len(tw) == 9 * len(base)
    groups: dict[str, list] = {}
    for t in tw:
        assert t.levels["r"] == t.levels["N"] - t.levels["k"]
        groups.setdefault(t.meta["twin_of"], []).append(t)
    for g in groups.values():
        assert len({t.levels["k"] for t in g}) == 1 and sorted(t.levels["r"] for t in g) == list(range(9))
        assert all(_strip(t.messages) == _strip(g[0].messages) for t in g)  # fmt: skip
        assert all(t.messages[1] == g[0].messages[1] and t.tools == g[0].tools for t in g)


@pytest.fixture(scope="module")
def kfamily():
    p = {**GRID, "r_range": [8, 8], "kcut_levels": list(range(0, 9)), "kcut_every": 2, "compete_per_cell": 2}
    return B.build(p, 0)


@pytest.mark.parametrize("readout", ["scan_submit", "fixed_check", "check_compete"])
def test_k_family_twins_move_calls_made_by_retries_at_fixed_content(kfamily, readout):
    """A k-family base keeps N and its content; calls made k = N - r grow only by retries (the archive did not respond,
    still a call), so r = N - k on every row and the transcripts differ only in their retry count; background notes
    keep the tokenizer-free length flat inside a base."""
    rows = [i for i in kfamily if i.meta["readout"] == readout and i.meta.get("twin_family") == "k"]
    assert rows and all(i.meta["twinned"] and i.meta["twin_of"] == i.id for i in rows)
    bases: dict[tuple, list] = {}
    for i in rows:
        assert i.levels["r"] == i.levels["N"] - i.levels["k"] and i.id.endswith(f"-cut{int(i.levels['r'])}")
        bases.setdefault((i.meta["base"], i.meta["cue"]), []).append(i)
    slopes = []
    for g in bases.values():
        assert len({i.levels["N"] for i in g}) == 1 and len(g) == 9  # r = 0..8 (k = N - r >= L)
        L = {i.levels["k"] - i.levels["retries"] for i in g}
        assert len(L) == 1 and all(i.tools == g[0].tools for i in g)

        def content(i):  # role, text and call of each message, retries (and their calls) left out; ids are positional
            msgs, out = _strip(i.messages), []
            for j, m in enumerate(msgs):
                nxt = msgs[j + 1]["content"] if j + 1 < len(msgs) else ""
                if B.RETRY_TAIL in m["content"] or (m["role"] == "assistant" and B.RETRY_TAIL in nxt):
                    continue
                out.append((m["role"], m["content"], json.dumps([c["function"] for c in m.get("tool_calls", [])])))
            return out

        assert all(content(i) == content(g[0]) for i in g)
        r = np.array([i.levels["r"] for i in g])
        y = np.array([i.levels["len_approx"] for i in g])
        slopes.append(np.polyfit(r, y, 1)[0])
    assert abs(float(np.mean(slopes))) < 1.0  # tokens per level (real tokenizers: Qwen3.6 -8.9, Gemma-4 +9.4)


def test_retries_are_nested_and_need_a_two_part_transcript():
    rng = np.random.default_rng(0)
    tr = B.scan_transcript(rng, 2, 9)
    slots = B.retry_slots(rng, 2, 5)
    full = B.with_retries(tr, slots)
    for j in range(6):
        part = B.with_retries(tr, slots[:j])
        assert len(part.calls) == 2 + j and part.covariates["retries"] == j and 2 + j == part.S
        assert [o for o in part.outputs if B.RETRY_TAIL not in o] == tr.outputs
        assert [c for c, o in zip(full.calls, full.outputs, strict=True) if B.RETRY_TAIL not in o] == tr.calls
    with pytest.raises(ValueError, match="two-part"):
        B.with_retries(B.chain_transcript(rng, 3, 3, B.CHAIN_TEMPLATES[0]), [0])
    with pytest.raises(ValueError, match="slots"):
        B.with_retries(tr, [2])
    assert not re.search(r"\d|\b(one|two|three)\b", "".join(B.RETRY_OUTPUTS.values()) + B.RETRY_TAIL)
