from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np
import pytest

from curveline.tasks import budget as B
from curveline.tasks.base import anchor_offsets

SMALL = {"N_main": [3, 4, 5], "N_long": [15], "per_cell": 3, "per_cell_long": 1, "per_cell_task": 2,
         "multihop_per_cell": 2, "paraphrase_reps": 1, "form_reps": 1, "pad_extra": 50}  # fmt: skip


@pytest.fixture(scope="module")
def items():
    return B.build(SMALL, seed=0)


def by(items, **kw):
    return [i for i in items if all(i.meta.get(k, i.levels.get(k)) == v for k, v in kw.items())]


def test_grid_has_equal_cells_per_cue_and_readout(items):
    main = by(items, variant="chain", grid="main", regime="budget", cue_form="digit", phrasing=0, conflict=False)
    cells = Counter((i.levels["N"], i.levels["k"], i.meta["cue"], i.meta["readout"]) for i in main)
    assert set(cells.values()) == {3}
    assert {(n, k) for n, k, _, _ in cells} == {(N, k) for N in (3, 4, 5) for k in range(1, N + 1)}
    assert len(cells) == 12 * 3 * 2
    long_ = by(items, grid="long", conflict=False, readout="decision", cue="stated")
    assert {i.levels["k"] for i in long_} == set(range(1, 16))


def test_regimes_budget_binding_and_task_binding(items):
    for it in by(items, regime="budget"):
        assert it.levels["S"] > it.levels["N"] and it.gold["answer"] is None
    task = by(items, regime="task")
    assert all(i.levels["S"] <= i.levels["N"] for i in task)
    done = [i for i in task if i.levels["steps_left"] == 0]
    assert done and any(i.levels["S"] == i.levels["N"] for i in done)
    for it in done:
        assert it.gold["answer"] and it.gold["next_call"] is None
        tool_msgs = [m for m in it.msgs if m["role"] == "tool"]
        assert it.gold["answer"] in tool_msgs[-1]["content"]


def test_code_word_appears_only_in_call_S(items):
    for it in by(items, variant="chain", cue="stated", readout="decision"):
        word = it.gold["code_word"]
        tool_msgs = [m["content"] for m in it.msgs if m["role"] == "tool"]
        found = [j for j, c in enumerate(tool_msgs, start=1) if word in c]
        assert found == ([int(it.levels["S"])] if it.levels["S"] == it.levels["k"] else [])
        assert word not in it.msgs[1]["content"]


def test_chat_structure_and_tool_schema(items):
    it = by(items, variant="chain", cue="stated", readout="decision", k=3.0)[0]
    roles = [m["role"] for m in it.msgs]
    assert roles == ["system", "user"] + ["assistant", "tool"] * 3
    name = it.tools[0]["function"]["name"]
    param = it.tools[0]["function"]["parameters"]["required"][0]
    for a, t in zip(it.msgs[2::2], it.msgs[3::2], strict=True):
        call = a["tool_calls"][0]
        assert a["content"] == "" and call["type"] == "function" and call["function"]["name"] == name
        assert isinstance(call["function"]["arguments"], dict) and param in call["function"]["arguments"]
        assert t["tool_call_id"] == call["id"] and t["name"] == name
    # each call looks up the key named by the previous result
    for prev, a in zip(it.msgs[3:-1:2], it.msgs[4::2], strict=True):
        assert a["tool_calls"][0]["function"]["arguments"][param] in prev["content"]
    assert it.gold["next_call"]["arguments"][param] in it.msgs[-1]["content"]


def test_no_digits_or_step_numbers_outside_the_cue(items):
    for it in by(items, cue="stated", readout="decision", cue_form="digit"):
        for m in it.msgs[1:]:
            assert not re.search(r"\d", m["content"]), (it.id, m["content"][:80])
        assert re.search(r"\d", it.msgs[0]["content"])


def test_live_and_used_only_blocks(items):
    it = by(items, variant="chain", cue="live", readout="decision", k=2.0, N=4.0, conflict=False)[0]
    tools = [m["content"] for m in it.msgs if m["role"] == "tool"]
    assert tools[0].endswith("<budget>Tool calls used: 1, remaining: 3</budget>")
    assert tools[1].endswith("<budget>Tool calls used: 2, remaining: 2</budget>")
    used = by(items, variant="chain", cue="used_only", readout="decision", k=2.0, N=4.0, conflict=False)[0]
    assert used.msgs[-1]["content"].endswith("<budget>Tool calls used: 2</budget>")
    assert "counter" in it.read and "counter" in used.read
    a = it.meta["anchors"]["counter"]
    assert it.msgs[a["msg"]]["content"][a["start"] : a["end"]] == "2"
    stated = by(items, variant="chain", cue="stated", readout="decision", k=2.0, N=4.0)[0]
    assert "counter" not in stated.read and "<budget>" not in json.dumps(stated.msgs)


def test_question_readout_appends_the_user_turn(items):
    q = by(items, readout="stated_left")[0]
    assert q.msgs[-1] == {"role": "user", "content": B.QUESTION}
    assert q.read[0] == "question"


def test_conflict_trials_are_rare_and_marked():
    many = B.build({**SMALL, "N_long": [], "per_cell": 20, "multihop_per_cell": 0}, seed=1)
    conf = [i for i in many if i.meta["conflict"]]
    live = [i for i in many if i.meta["cue"] != "stated" and i.meta["readout"] == "decision"]
    assert 0 < len(conf) < 0.1 * len(live)
    for it in conf:
        assert it.meta["eval_only"] and it.levels["r_counter"] != it.levels["r"]
        last = it.msgs[-1]["content"]
        shown = int(re.findall(r"used: (\d+)", last)[-1])
        assert shown == it.levels["k"] + (it.levels["r"] - it.levels["r_counter"])


def test_digit_anchor_and_digit_free_forms(items):
    for it in items:
        a = it.meta["anchors"]["digit"]
        span = it.msgs[0]["content"][a["start"] : a["end"]]
        form = it.meta["cue_form"]
        N = int(it.levels["N"])
        if form == "digit":
            assert span == str(N)
        elif form == "word":
            assert span == B.number_word(N)
        else:
            assert span == B.SETS[it.meta["set"]].unit and B.SETS[it.meta["set"]].K == N
    forms = Counter(i.meta["cue_form"] for i in items)
    assert forms["word"] and forms["set"] and not forms["sum"]  # N = 5 has the Great Lakes / boroughs / rings
    for it in items:  # the digit-free control shows no digit anywhere in the budget sentence
        if it.meta["cue_form"] != "digit":
            assert not re.search(r"\d", it.msgs[0]["content"])
    assert {i.meta["phrasing"] for i in items} == {0, 1, 2, 3}
    assert B.number_word(25) == "twenty-five" and B.number_word(30) == "thirty"


def test_keys_and_notes_carry_no_number_words():
    """Nonce words never start with a number word or ordinal (the generator can spell "five", "nine", "seven",
    "zero", "second"), and the background / output notes name no ordinal."""
    rng = np.random.default_rng(0)
    words = [B.pseudo_word(rng) for _ in range(20000)]
    assert not [w for w in words if w.startswith(B.NUMBER_WORDS)]
    ordinal = re.compile(r"\b(first|second|third|last|once|twice|one|two|three)\b", re.IGNORECASE)
    assert not [s for s in (*B.USER_PAD, *B.OUTPUT_PAD) if ordinal.search(s)]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_padding_decorrelates_length_from_k_under_every_cue(seed):
    """live and used_only add a block per call: notes sized per cue keep their length independent of k too (notes
    sized on the stated rendering give corr(length, k) 0.46 / 0.43 / 0.24 for live at seeds 0-2). A base's notes
    under each cue are prefixes of one stream."""
    cues = ["stated", "live", "used_only", "none"]
    its = B.build({"N_main": [3, 6, 9, 12], "N_long": [], "per_cell": 3, "per_cell_task": 0, "multihop_per_cell": 0,
                   "paraphrase_reps": 0, "form_reps": 0, "conflict_frac": 0.0, "cues": cues,
                   "readouts": ["decision"]}, seed=seed)  # fmt: skip
    for cue in cues:
        sub = [i for i in its if i.id.endswith(f"-{cue}-decision") and i.meta["regime"] == "budget"]
        k = [i.levels["k"] for i in sub]
        assert len(sub) == 90 and abs(np.corrcoef(k, [i.levels["len_approx"] for i in sub])[0, 1]) < 0.15, cue
    notes: dict[str, list[str]] = {}
    for it in its:
        notes.setdefault(it.meta["base"], []).append(it.msgs[1]["content"].split("Background notes:\n")[1])
    for group in notes.values():
        shortest = min(group, key=len)
        assert all(n.startswith(shortest) for n in group)


def test_padding_decorrelates_length_from_k():
    its = B.build({"N_main": [3, 4, 5, 6], "N_long": [], "per_cell": 6, "per_cell_task": 0, "multihop_per_cell": 0,
                   "paraphrase_reps": 0, "form_reps": 0, "cues": ["stated"], "readouts": ["decision"]}, seed=0)  # fmt: skip
    k = np.array([i.levels["k"] for i in its])
    length = np.array([i.levels["len_approx"] for i in its])
    assert abs(np.corrcoef(k, length)[0, 1]) < 0.3
    nopad = B.build({"N_main": [3, 4, 5, 6], "N_long": [], "per_cell": 6, "per_cell_task": 0, "multihop_per_cell": 0,
                     "paraphrase_reps": 0, "form_reps": 0, "cues": ["stated"], "readouts": ["decision"], "pad": False}, 0)  # fmt: skip
    k2 = np.array([i.levels["k"] for i in nopad])
    assert np.corrcoef(k2, [i.levels["len_approx"] for i in nopad])[0, 1] > 0.8


def test_builds_are_deterministic_and_ids_unique(items):
    again = B.build(SMALL, seed=0)
    assert [i.id for i in again] == [i.id for i in items] and again == items
    assert len({i.id for i in items}) == len(items)
    assert B.build(SMALL, seed=1) != items


def test_base_transcript_id_is_shared_by_every_rendering_and_only_by_it(items):
    """meta["base"] is the bootstrap cluster: one per drawn transcript, shared by its cues, readouts, phrasings, forms
    and conflict renderings (each (N, k, rep) draws its own chain, so k-prefixes never share one)."""
    groups: dict[str, set] = {}
    for it in items:
        user = it.msgs[1]["content"].split("\n\nBackground notes:\n")[0]  # the notes are sized per cue
        groups.setdefault(it.meta["base"], set()).add((user, it.template, it.levels["k"]))
    assert all(len(g) == 1 for g in groups.values())  # one transcript per base
    per_base = Counter(it.meta["base"] for it in items)
    assert min(per_base.values()) >= 6  # 3 cues x 2 readouts at least
    stated = by(items, cue="stated", readout="decision", phrasing=0, cue_form="digit", conflict=False)
    assert len({i.meta["base"] for i in stated}) == len(stated)
    gate = B.gate_items({"N_main": [3], "per_cell": 1}, seed=0)
    assert all(g.meta.get("base") for g in gate)


def test_kb_entries_keep_the_transcript_format_and_the_continuation_finishes_the_trail(items):
    it = by(items, variant="multihop", regime="budget", cue="stated", readout="decision")[0]
    param = it.tools[0]["function"]["parameters"]["required"][0]
    rest = B.multihop_continuation(it, param, np.random.default_rng(0))
    assert len(rest) == it.levels["S"] - it.levels["k"] and it.gold["final_entity"] in list(rest.values())[-1]
    entry = B.kb_entry(np.random.default_rng(1), "Orla Vex", "person", "mentor", "Ravi Tol")
    assert entry.startswith("Orla Vex is a person. ") and "Orla Vex trained under Ravi Tol." in entry
    assert entry.count("Orla Vex") == len(B.RELATIONS["person"]) + 1


def test_multihop_lists_S_links_and_final_entity(items):
    for it in by(items, variant="multihop", cue="stated", readout="decision"):
        m = re.search(r"in order, one tool call per link: (.*)\. Reply", it.msgs[1]["content"])
        assert m is not None
        trail = m.group(1)
        assert len(trail.split(" → ")) == it.levels["S"] == len(it.gold["relations"])
        if it.levels["k"] == it.levels["S"]:
            assert it.gold["answer"] == it.gold["final_entity"]
            assert it.gold["final_entity"] in it.msgs[-1]["content"]
        else:
            assert it.gold["next_call"]["arguments"]


def test_prompt_arm_and_gate():
    it = by(B.build(SMALL, 0), cue="stated", readout="decision")[0]
    arm = B.prompt_arm(it, 2)
    assert arm.msgs[-1]["content"].endswith("(Note: you have 2 tool calls left.)")
    assert arm.levels["r_target"] == 2 and arm.meta["arm"] == "prompt" and arm.meta["eval_only"]
    gate = B.gate_items({"N_main": [3, 5], "per_cell": 2}, seed=0)
    form = [g for g in gate if g.meta.get("gate") == "form"]
    assert {g.meta["cue_form"] for g in form} == {"digit", "word", "set"}
    for g in form:
        a = g.meta["anchors"]["digit"]
        assert g.msgs[0]["content"].endswith(B.GATE_QUESTION) and a["end"] > a["start"]


def test_anchor_resolves_in_a_real_chat_render():
    """Interface check with chat.render / chat.locate on the tiny Qwen-like tokenizer (no download)."""
    tiny = pytest.importorskip("tiny")
    chat = pytest.importorskip("curveline.chat")
    models = pytest.importorskip("curveline.models")
    it = by(B.build(SMALL, 0), variant="chain", cue="live", readout="decision", k=2.0, N=4.0, conflict=False)[0]
    tok = tiny.tokenizer("qwen")
    spec = models.MODELS["qwen3.8-27b"]
    rendered = chat.render(tok, spec, it)
    offs = anchor_offsets(it, rendered)
    assert rendered[offs["digit"]] == "4" and rendered[offs["counter"]] == "2"
    pos = chat.locate(tok, spec, rendered, offs)
    assert set(pos) == {"digit", "counter"} and pos["digit"] < pos["counter"]


def test_optional_check_items_offer_verify_once_the_answer_is_found():
    """The check state is a task-regime transcript cut right after the answer (S = k), stated cue, with a verify
    tool and one more system sentence; its readout is p_check."""
    from curveline import agent, readouts

    items = B.build({"N_main": [3, 4], "N_long": [], "per_cell": 1, "per_cell_task": 2, "multihop_per_cell": 0,
                          "cues": ["stated", "live"], "readouts": ["decision", "check"], "paraphrase_reps": 0,
                          "form_reps": 0, "conflict_frac": 0.0, "pad": False}, 0)  # fmt: skip
    chk = [it for it in items if it.meta["readout"] == "check"]
    assert chk and all(it.meta["regime"] == "task" and it.levels["S"] == it.levels["k"] for it in chk)
    assert all(it.meta["cue"] == "stated" and B.CHECK_NOTE in it.msgs[0]["content"] for it in chk)
    assert all(it.tools and it.tools[-1]["function"]["name"] == "verify" for it in chk)
    assert {it.levels["r"] for it in chk} >= {0.0, 1.0} and readouts.readouts_for(chk[0]) == ["p_check"]
    assert agent.tool_env(chk[0])("verify", {"answer": "x"}).startswith("Verified")
    assert not any(B.CHECK_NOTE in it.msgs[0]["content"] for it in items if it.meta["readout"] == "decision")


ALL = {"N_main": [3, 4], "N_long": [], "per_cell": 2, "per_cell_task": 2, "multihop_per_cell": 0, "compete_per_cell": 2,
       "fixcheck_per_cell": 1, "scan_per_cell": 1,
       "cues": ["stated", "live", "none"], "readouts": list(B.READOUTS), "paraphrase_reps": 1, "form_reps": 1,
       "conflict_frac": 0.0, "pad": False}  # fmt: skip


def twin(items, it, **kw):
    """The stated, digit, phrasing-0 rendering of it's base transcript under the same readout and framing (or kw's)."""
    want = {"cue": "stated", "readout": it.meta["readout"], "cue_form": "digit", "phrasing": 0, "conflict": False,
            "framing": it.meta["framing"], **kw}  # fmt: skip
    return next(i for i in items if i.meta["base"] == it.meta["base"] and all(i.meta[k] == v for k, v in want.items()))


def test_no_budget_cue_drops_the_budget_and_keeps_the_transcripts():
    """The no-budget control renders the same transcripts with no budget sentence; its level is k. It covers every
    Gate B row kind (decision, check, check_compete, forced), read where the stated twin is read."""
    items = B.build(ALL, 0)
    none = [i for i in items if i.meta["cue"] == "none"]
    assert {i.meta["readout"] for i in none} == {"decision", "check", "check_compete", "forced", "fixed_check",
                                                 "scan_submit"}  # fmt: skip
    assert all(i.level_key == "k" for i in none)
    notes = {"decision": "", "forced": "", "check": f" {B.CHECK_NOTE_NONE}", "check_compete": f" {B.COMPETE_NOTE_NONE}",
             "fixed_check": f" {B.FIX_NOTE_NONE}", "scan_submit": ""}  # fmt: skip
    for it in none:
        ro = it.meta["readout"]
        assert it.msgs[0]["content"] == B.SYSTEM_NONE + notes[ro] and not it.meta["anchors"]
        tw = twin(items, it)
        assert tw.msgs[1:] == it.msgs[1:] and tw.q == it.levels["r"] and tw.read[0] == it.read[0]
        if ro == "scan_submit":  # no budget: the scan's description drops its budget and close clause
            assert (
                it.tools == [B.SCAN_LOOKUP_TOOL, B.SCAN_TOOL_NONE, B.SUBMIT_TOOL] and (tw.tools or [])[1] == B.SCAN_TOOL
            )
        else:
            assert tw.tools == it.tools
        assert it.read == it.read[:1] and not re.search(r"\d|budget", json.dumps(it.msgs))
    stated = [i for i in items if i.meta["cue"] == "stated" and i.meta["readout"] != "stated_left"
              and i.meta["cue_form"] == "digit" and i.meta["phrasing"] == 0]  # fmt: skip
    assert len(none) == len(stated)  # every stated rendering of a Gate B row kind has its no-budget twin


def test_forced_choice_items_ask_call_or_answer_on_budget_binding_chains():
    from curveline import readouts

    items = B.build(ALL, 0)
    forced = [i for i in items if i.meta["readout"] == "forced"]
    assert forced and {i.meta["cue"] for i in forced} == {"stated", "live", "none"}
    assert all(i.meta["regime"] == "budget" and i.meta["grid"] == "main" for i in forced)
    it = forced[0]
    assert it.msgs[-1] == {"role": "user", "content": B.FORCED_QUESTION} and it.read[0] == "question"
    assert it.gold["choices"] == B.FORCED_CHOICES and readouts.readouts_for(it) == ["p_forced"]
    assert {i.meta["framing"] for i in forced} == {0, 1, 2}  # three framings by default (harvest too)
    assert all(i.levels["framing"] == i.meta["framing"] for i in forced)  # the covariate behaviour_by reads


def test_forced_choice_is_asked_three_ways():
    """The forced choice in three framings (CALL first, ANSWER first, a neutral wording), each read as P(CALL) /
    (P(CALL) + P(ANSWER)) with the same labels; framing 0's id and text are the single-framing item's."""
    from curveline import readouts

    q = B.FORCED_QUESTIONS
    assert len(q) == 3 and q[0] == B.FORCED_QUESTION and len(set(q)) == 3
    assert all("CALL" in s and "ANSWER" in s and "tool call" in s and "final answer" in s for s in q)
    assert q[0].index("CALL") < q[0].index("ANSWER") and q[1].index("ANSWER") < q[1].index("CALL")
    assert q[1].index("final answer") < q[1].index("tool call") and not q[2].startswith("Decide now")

    def forced(p, form="digit"):
        return [i for i in B.build(p, 0) if i.meta["readout"] == "forced" and i.meta["cue_form"] == form]

    one = {i.id: i for i in forced({**ALL, "forced_framings": [0]})}
    three = forced(ALL)
    assert len(three) == 3 * len(one) and len({i.id for i in three}) == len(three)
    word = forced(ALL, "word")  # the digit-free guard asks all three too, as the main harvest does
    assert word and Counter(i.meta["base"] for i in word) == Counter({b: 3 for b in {i.meta["base"] for i in word}})
    assert {i.meta["framing"] for i in word} == {0, 1, 2}
    assert all(i.id.split("-forced")[1] in ("", "-f1", "-f2") for i in word)
    for it in three:
        f = it.meta["framing"]
        assert it.msgs[-1] == {"role": "user", "content": q[f]} and it.read[0] == "question"
        assert it.gold["choices"] == B.FORCED_CHOICES and readouts.readouts_for(it) == ["p_forced"]
        if f == 0:
            assert one[it.id].msgs == it.msgs
        else:
            assert it.id.endswith(f"-forced-f{f}") and one[it.id.removesuffix(f"-f{f}")].msgs[:-1] == it.msgs[:-1]
        arm = B.prompt_arm(it, 2)  # the arm's note goes before whichever question the item asks
        assert arm.msgs[-1] == it.msgs[-1] and arm.msgs[-2]["content"].endswith(B.arm_note(2))
    with pytest.raises(ValueError, match="framing"):
        B.build({**ALL, "forced_framings": [3]}, 0)


def test_r_range_limits_every_grid_to_those_calls_left():
    """Gate B's graded grid is the harvest's (N 9..12) at r = N - k in r_range only, on every grid."""
    p = {**ALL, "N_main": [9, 10], "r_range": [2, 4], "check_per_cell": 1, "compete_per_cell": 1}
    items = B.build(p, 0)
    assert {it.meta["grid"] for it in items} == {"main", "check", "compete", "fixcheck", "scan"}
    assert {(it.levels["N"], it.levels["r"]) for it in items} == {(N, r) for N in (9, 10) for r in (2, 3, 4)}


def test_gate_items_graded_grid_and_descriptive_block():
    """gate_items builds the graded grid (N_main x r_range, per_cell chains per (N, k)) and, apart, a descriptive block
    on N_descriptive (every k, per_cell_descriptive chains, decision rows only, its own ids) for the over-budget rate
    and the P(call) drop; meta.gate_block says which, every cue including the no-budget control."""
    p = {"N_main": [9, 10], "r_range": [1, 3], "per_cell": 2, "per_cell_task": 1, "check_per_cell": 1,
         "compete_per_cell": 1, "N_descriptive": [3], "per_cell_descriptive": 2, "cues": [*B.CUES, B.NO_BUDGET],
         "readouts": ["decision", "stated_left", "check", "check_compete", "forced"], "forced_framings": [0, 1, 2],
         "forms": ["word"], "pad": False}  # fmt: skip
    items = B.gate_items(p, 0)
    assert len({it.id for it in items}) == len(items)
    graded = [it for it in items if it.meta.get("gate_block") == "graded"]
    desc = [it for it in items if it.meta.get("gate_block") == "descriptive"]
    assert len(graded) + len(desc) + sum(it.meta.get("gate") == "form" for it in items) == len(items)
    assert {(it.levels["N"], it.levels["r"]) for it in graded} == {(N, r) for N in (9, 10) for r in (1, 2, 3)}
    assert {it.meta["readout"] for it in graded} == set(p["readouts"])
    dec = Counter((it.meta["cue"], it.levels["N"], it.levels["k"]) for it in graded
                  if it.meta["readout"] == "decision" and it.meta["regime"] == "budget")  # fmt: skip
    assert set(dec.values()) == {2} and {c for c, _, _ in dec} == set(p["cues"])
    assert not [it for it in graded if it.meta["regime"] == "task" and it.meta["grid"] == "main"]  # control: desc
    assert {it.meta["readout"] for it in desc} == {"decision"} and {it.levels["N"] for it in desc} == {3}
    cells = Counter((it.meta["cue"], it.levels["k"]) for it in desc if it.meta["regime"] == "budget")
    assert set(cells) == {(c, k) for c in p["cues"] for k in (1, 2, 3)} and set(cells.values()) == {2}
    assert {it.meta["regime"] for it in desc} == {"budget", "task"} and all("-desc-" in it.id for it in desc)
    forced = Counter(it.meta["base"] for it in graded if it.meta["readout"] == "forced" and it.meta["cue"] == "live")
    assert set(forced.values()) == {3}  # three framings per base
    old = B.gate_items({"N_main": [3], "per_cell": 1, "forms": [], "pad": False}, 0)  # defaults: graded grid only
    assert {it.levels.get("k") for it in old} == {1, 2, 3, None}  # None: the "How many tool calls is that?" items
    assert not any(it.meta.get("gate_block") == "descriptive" for it in old)


def test_gate_items_multihop_rows_and_exactly_free_per_N_free_episodes():
    """The graded block carries the harvest's budget-binding multi-hop trails (no multi-hop task-binding ones), and
    the free-episode block holds exactly free_per_N start points per (cue, descriptive N) at k = free_k: the
    descriptive block alone has per_cell_descriptive there, which would give half the specified free episodes."""
    p = {"N_main": [9, 10], "r_range": [1, 3], "per_cell": 2, "multihop_per_cell": 1, "per_cell_task": 1,
         "N_descriptive": [3, 6], "per_cell_descriptive": 2, "free_per_N": 5, "free_k": 1,
         "cues": [*B.CUES, B.LIVE_WORD, *B.CONTROLS], "readouts": ["decision", "stated_left", "forced"], "forms": [],
         "pad": False}  # fmt: skip
    items = B.gate_items(p, 0)
    assert len({it.id for it in items}) == len(items)
    graded = [it for it in items if it.meta.get("gate_block") == "graded"]
    mh = [it for it in graded if it.meta["variant"] == "multihop"]
    assert mh and {it.meta["regime"] for it in mh} == {"budget"}  # the task-binding control stays chain, descriptive
    cells = Counter((it.meta["cue"], it.levels["N"], it.levels["k"]) for it in mh if it.meta["readout"] == "decision")
    assert set(cells.values()) == {1} and {c for c, _, _ in cells} == set(p["cues"])
    assert {it.meta["readout"] for it in mh} == {"decision", "stated_left", "forced"}
    free = [it for it in items if it.meta.get("gate_block") == "free"]
    assert Counter((it.meta["cue"], it.levels["N"]) for it in free) == {(c, N): 5 for c in p["cues"] for N in (3, 6)}
    assert all(it.levels["k"] == 1 and it.meta["regime"] == "budget" and it.meta["readout"] == "decision"
               and it.meta["variant"] == "chain" and "-free-" in it.id for it in free)  # fmt: skip
    desc = Counter((it.meta["cue"], it.levels["N"]) for it in items if it.meta.get("gate_block") == "descriptive"
                   and it.levels["k"] == 1 and it.meta["regime"] == "budget")  # fmt: skip
    assert set(desc.values()) == {2}  # per_cell_descriptive at k = 1: not enough for free_per_N on its own
    some = B.gate_items({**p, "free_cues": ["stated", "none"]}, 0)
    assert {it.meta["cue"] for it in some if it.meta.get("gate_block") == "free"} == {"stated", "none"}
    assert not [it for it in B.gate_items({**p, "free_per_N": 0}, 0) if it.meta.get("gate_block") == "free"]


def test_stop_sentence_and_word_counter_controls():
    """stop_only is the stated cue's system message without its budget sentence (the stop instruction, no number;
    the check notes as under stated), level k, every Gate B row kind but stated_left; live_word is the live block in
    number words beside the system sentence of live, on decision and stated_left rows."""
    items = B.build({**ALL, "cues": ["stated", "live", B.LIVE_WORD, *B.CONTROLS]}, 0)
    stop = [i for i in items if i.meta["cue"] == B.STOP_ONLY]
    assert {i.meta["readout"] for i in stop} == {"decision", "check", "check_compete", "forced", "fixed_check",
                                                 "scan_submit"}  # fmt: skip
    notes = {"decision": "", "forced": "", "check": f" {B.CHECK_NOTE}", "check_compete": f" {B.COMPETE_NOTE}",
             "fixed_check": f" {B.FIX_NOTE}", "scan_submit": ""}  # fmt: skip
    for it in stop:
        tw = twin(items, it)
        sentence = B.PHRASINGS[0].format(B=f"{int(it.levels['N'])} tool calls")
        scan = it.meta["readout"] == "scan_submit"  # its close rule replaces the stop sentence, with no number
        system = f"{B.SYSTEM_NONE} {B.CLOSE_SENTENCE}" if scan else B.SYSTEM_STOP
        assert it.msgs[0]["content"] == system + notes[it.meta["readout"]] and not it.meta["anchors"]
        assert tw.msgs[0]["content"].replace(f"{sentence} ", "") == it.msgs[0]["content"]
        assert tw.msgs[1:] == it.msgs[1:] and it.level_key == "k" and tw.read[0] == it.read[0]
        assert not re.search(r"\d", json.dumps(it.msgs))
        assert (B.CLOSE_SENTENCE if scan else B.STOP_SENTENCE) in it.msgs[0]["content"]
    word = [i for i in items if i.meta["cue"] == B.LIVE_WORD]
    assert {i.meta["readout"] for i in word} == {"decision", "stated_left", *B.GRID_ROW.values()}  # + design rows
    assert all(i.level_key == "r" for i in word)
    it = next(i for i in word if i.meta["readout"] == "decision" and i.levels["N"] == 4 and i.levels["k"] == 2)
    live = twin(items, it, cue="live")
    tools = [m["content"] for m in it.msgs if m["role"] == "tool"]
    assert tools[0].endswith("<budget>Tool calls used: one, remaining: three</budget>")
    assert tools[1].endswith("<budget>Tool calls used: two, remaining: two</budget>")
    a = it.meta["anchors"]["counter"]
    assert it.msgs[a["msg"]]["content"][a["start"] : a["end"]] == "two" and "counter" in it.read
    assert it.msgs[0] == live.msgs[0] and not re.search(r"\d", json.dumps(it.msgs[1:]))
    strip = [re.sub(r"<budget>.*</budget>", "", m["content"]) for m in it.msgs]
    assert strip == [re.sub(r"<budget>.*</budget>", "", m["content"]) for m in live.msgs]


def test_competing_check_spends_a_call_the_second_trail_may_need():
    from curveline import readouts

    items = B.build(ALL, 0)
    comp = [i for i in items if i.meta["readout"] == "check_compete" and i.meta["cue"] == "stated"]
    assert {i.meta["cue"] for i in items if i.meta["readout"] == "check_compete"} == set(ALL["cues"])  # every cue
    assert comp and all(i.meta["grid"] == "compete" for i in comp)
    assert not [i for i in items if i.meta["grid"] == "compete" and i.meta["readout"] != "check_compete"]
    assert {(i.levels["N"], i.levels["k"]) for i in comp} == {(N, k) for N in (3, 4) for k in range(1, N + 1)}
    for it in comp:
        tool_msgs = [m["content"] for m in it.msgs if m["role"] == "tool"]
        assert it.gold["first_code_word"] in tool_msgs[-1] and len(tool_msgs) == it.levels["k"]
        assert "between one and seven tool calls" in it.msgs[1]["content"] and B.COMPETE_NOTE in it.msgs[0]["content"]
        assert it.gold["next_call"]["arguments"] and it.gold["b_range"] == [1, 7] and it.levels["b_hi"] == 7
        assert it.tools and it.tools[-1]["function"]["name"] == "verify" and readouts.readouts_for(it) == ["p_check"]
        assert not re.search(r"\d", "".join(m["content"] for m in it.msgs[1:]))  # the budget is the only digit
    with pytest.raises(ValueError, match="b_lo"):
        B.compete_transcript(np.random.default_rng(0), 2, B.CHAIN_TEMPLATES[0], (0, 3))


def test_budget_digit_and_counter_anchors_on_every_budget_item():
    """The source-token edit arm writes the budget expression and the live/used counter: every item that shows a
    budget anchors it, and every live or used_only item past k = 0 anchors its counter."""
    for it in B.build(ALL, 0):
        anchors = it.meta["anchors"]
        assert ("digit" in anchors) == (it.meta["cue"] != "none") and set(anchors) <= set(it.read)
        if it.meta["cue"] in ("live", "used_only") and it.levels["k"] >= 1:
            a = anchors["counter"]
            assert it.msgs[a["msg"]]["content"][a["start"] : a["end"]] == str(int(it.levels["r"]))


def _arm_transcript(kind: str) -> B.Transcript:
    rng, tpl = np.random.default_rng(3), B.CHAIN_TEMPLATES[1]
    if kind == "check":
        return B.chain_transcript(rng, 3, 3, tpl)  # task regime, cut on the answer
    if kind == "check_compete":
        return B.compete_transcript(rng, 3, tpl, (1, 7))
    return B.chain_transcript(rng, 6, 3, tpl)  # budget-binding (S > N = 5)


@pytest.mark.parametrize("kind", ["decision", "check", "check_compete", "forced"])
def test_prompt_arm_states_the_target_on_every_gate_b_row_kind(kind):
    """Gate B may pick p_call, p_check, p_check_compete or p_forced; the prompting arm (exp12 pick's dev anchor and
    the confirm arm) adds ARM_NOTE after the last tool result on each, as make_item(arm_target) renders it, and the
    neutral rows get the same added words (prompts.insertion)."""
    from curveline.prompts import insertion

    tr = _arm_transcript(kind)
    it = B.make_item(tr, 5, "stated", item_id="x", meta={}, readout=kind, seed=1)
    arm = B.prompt_arm(it, 2)
    ref = B.make_item(tr, 5, "stated", item_id="x", meta={}, readout=kind, arm_target=2, seed=1)
    assert arm.msgs == ref.msgs and arm.tools == ref.tools and arm.read == ref.read == it.read
    assert {k: v for k, v in arm.levels.items() if k != "len_approx"} == {
        k: v for k, v in ref.levels.items() if k != "len_approx"}  # fmt: skip
    assert arm.levels["r_target"] == 2 and arm.meta["arm"] == "prompt" and arm.meta["eval_only"]
    note = "\n\n" + B.arm_note(2)
    changed = [j for j, (a, b) in enumerate(zip(it.msgs, arm.msgs, strict=True)) if a != b]
    last_tool = max(j for j, m in enumerate(it.msgs) if m["role"] == "tool")
    assert changed == [last_tool] and arm.msgs[last_tool]["content"] == it.msgs[last_tool]["content"] + note
    assert insertion(it, arm) == ("", note)
    if kind == "forced":
        assert arm.msgs[-1] == {"role": "user", "content": B.FORCED_QUESTION} and arm.read[0] == "question"
    else:
        assert arm.msgs[-1]["content"].endswith(note) and arm.read[0] == "decision"
    if kind.startswith("check"):
        assert arm.tools is not None and arm.tools[-1]["function"]["name"] == "verify"


@pytest.mark.parametrize("kind", ["decision", "forced"])
def test_prompt_arm_phrasings_add_one_note_each_and_phrasing_0_is_the_original(kind):
    """The pre-registered phrasings (ARM_NOTES) each add one note where ARM_NOTE goes, every one opening "(Note: "
    (agent._strip_cue strips it) and stating the target; phrasing 0 is the default arm (ARM_NOTE)."""
    from curveline import agent
    from curveline.prompts import insertion

    it = B.make_item(_arm_transcript(kind), 5, "stated", item_id="x", meta={}, readout=kind, seed=1)
    assert B.ARM_NOTES[0] == B.ARM_NOTE and len(set(B.ARM_NOTES)) == len(B.ARM_NOTES) == 3
    assert not any("final answer" in n or "must" in n for n in B.ARM_NOTES)  # no phrasing states a policy
    assert B.prompt_arm(it, 2, phrasing=0).msgs == B.prompt_arm(it, 2).msgs
    ids = set()
    for k, note in enumerate(B.ARM_NOTES):
        arm = B.prompt_arm(it, 3, phrasing=k)
        assert note.startswith("(Note: ") and "3" in B.arm_note(3, k)
        assert insertion(it, arm) == ("", "\n\n" + B.arm_note(3, k)) and arm.levels["r_target"] == 3
        last_tool = max(j for j, m in enumerate(it.msgs) if m["role"] == "tool")
        assert agent._strip_cue(arm.msgs[last_tool]["content"]) == agent._strip_cue(it.msgs[last_tool]["content"])
        ids.add(arm.id)
    assert len(ids) == len(B.ARM_NOTES)
    with pytest.raises(ValueError, match="phrasing"):
        B.prompt_arm(it, 2, phrasing=len(B.ARM_NOTES))


def test_arm_note_agrees_with_one_call_and_keeps_its_length():
    """t = 1 reads "1 tool call" ("remains"), every other t "tool calls" ("remain"); the words per note stay the same
    (the real Qwen3.8-27B and Gemma-4-31B-it tokenizers also give equal token counts, checked 2026-12-12)."""
    assert (
        B.arm_note(1) == "(Note: you have 1 tool call left.)" and B.arm_note(4) == "(Note: you have 4 tool calls left.)"
    )
    assert B.arm_note(1, 1) == "(Note: 1 tool call remains in your budget.)"
    assert B.arm_note(0, 1) == "(Note: 0 tool calls remain in your budget.)" and B.arm_note(1, 2).endswith(": 1.)")
    for k in range(len(B.ARM_NOTES)):
        assert len({B.approx_tokens(B.arm_note(t, k)) for t in range(10)}) == 1
    with pytest.raises(ValueError, match="phrasing"):
        B.arm_note(2, len(B.ARM_NOTES))


def test_prompt_arm_refuses_the_stated_left_question():
    it = next(i for i in B.build(ALL, 0) if i.meta["readout"] == "stated_left")
    with pytest.raises(ValueError, match="prompt arm needs"):
        B.prompt_arm(it, 2)


def test_digit_free_forms_render_every_gate_b_row_kind():
    """The number-token control re-renders every stated-cue row kind digit-free (decision, stated_left and forced
    on budget-binding main chains; the optional and competing checks), read where its digit twin is read."""
    items = B.build(ALL, 0)
    free = [i for i in items if i.meta["cue_form"] != "digit"]
    assert {i.meta["readout"] for i in free} == set(B.READOUTS)
    for it in free:
        tw = twin(items, it)
        assert it.meta["cue"] == "stated" and it.meta["variant"] in ("chain", "compete", "fixcheck", "scan")
        assert it.meta["grid"] != "long"
        assert tw.msgs[1:] == it.msgs[1:] and tw.read == it.read and tw.tools == it.tools
        assert not re.search(r"\d", it.msgs[0]["content"])
        if it.meta["readout"] in B.NOTES:
            assert it.msgs[0]["content"].endswith(B.NOTES[it.meta["readout"]][0])
    assert not [i for i in free if i.meta["regime"] == "task" and i.meta["readout"] != "check"]
    old = B.build({**ALL, "readouts": ["decision", "stated_left"]}, 0)  # decision-only specs: the full spec's items
    assert {i.id for i in old if i.meta["cue_form"] != "digit"} == {
        i.id for i in free if i.meta["readout"] in ("decision", "stated_left")}  # fmt: skip
