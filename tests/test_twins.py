"""Twin items (review 6: metric): the same transcript with its budget or list length rewritten to a target level is
exactly what the task's own builder renders at that level; items without a twin say so (None)."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from curveline import pipeline
from curveline.run import load_spec
from curveline.tasks import budget, lists, twins

ROOT = Path(__file__).resolve().parents[1]


def _transcript(seed: int = 0, S: int = 14, k: int = 3) -> budget.Transcript:
    rng = np.random.default_rng(seed)
    tr = budget.chain_transcript(rng, S, k, budget.CHAIN_TEMPLATES[0])
    tr.filler = "Some background notes."
    return tr


@pytest.mark.parametrize("cue", ["stated", "live", "used_only"])
@pytest.mark.parametrize("readout", ["decision", "forced", "stated_left", "check"])
@pytest.mark.parametrize("form", ["digit", "word"])
def test_budget_twin_is_the_same_transcript_at_the_target(cue, readout, form):
    tr = _transcript()
    item = budget.make_item(tr, 9, cue, item_id="x", meta={"base": "b"}, readout=readout, form=form, seed=5)
    want = budget.make_item(tr, 7, cue, item_id="y", meta={"base": "b"}, readout=readout, form=form, seed=5)
    got = twins.twin(item, 4.0)  # k = 3: r* = 4 -> N' = 7
    assert got is not None
    assert got.messages == want.messages
    assert got.levels["r"] == 4 and got.levels["N"] == 7 and got.levels["k"] == 3
    assert got.levels["len_approx"] == want.levels["len_approx"]
    assert got.meta["anchors"] == want.meta["anchors"]
    assert got.meta["eval_only"] and got.meta["twin_of"] == "x" and got.id == "x-twin4"
    assert got.tools == want.tools and got.read == want.read


def test_budget_twin_two_digit_budget_moves_the_counter_anchor():
    tr = _transcript(S=20, k=2)
    item = budget.make_item(tr, 9, "live", item_id="x", meta={}, seed=1)
    want = budget.make_item(tr, 12, "live", item_id="y", meta={}, seed=1)
    got = twins.budget_twin(item, 10)
    assert got is not None and got.messages == want.messages and got.meta["anchors"] == want.meta["anchors"]


def test_no_budget_twin_where_none_exists():
    tr = _transcript()
    cases: list[tuple[str, dict[str, Any]]] = [("none", {}), ("stated", {"form": "set"}), ("live", {"delta": 1}),
                                               ("stated", {"arm_target": 2})]  # fmt: skip
    for cue, kw in cases:
        N = 7 if kw.get("form") == "set" else 9
        item = budget.make_item(tr, N, cue, item_id="x", meta={}, seed=0, **kw)
        assert twins.twin(item, 4.0) is None, (cue, kw)
    item = budget.make_item(tr, 9, "stated", item_id="x", meta={}, seed=0)
    assert twins.twin(item, 4.5) is None and twins.twin(item, -1) is None
    with pytest.raises(ValueError, match="budget anchor"):
        twins.budget_twin(item.__class__(**{**item.__dict__, "levels": {**item.levels, "N": 8}}), 4)


def test_lists_twin_asks_for_e_plus_left_items():
    order = list(lists.POOLS["sports"][:9])
    kw: dict[str, Any] = {"template": "pool:sports", "fmt": "commas", "e_min": 1, "readouts": ["decision", "stated_left"],
          "gold": {"members": order, "aliases": {}}, "meta": {"kind": "instructed", "base": "b"}}  # fmt: skip
    big = lists._cut_items(
        base_id="L9", user=lists.user_prompt("List 9 sports", "any", "commas"), order_list=order, **kw
    )
    small = lists._cut_items(base_id="L6", user=lists.user_prompt("List 6 sports", "any", "commas"),
                             order_list=order[:6], **kw)  # fmt: skip
    for ro in ("decision", "stated_left"):
        item = next(it for it in big if it.levels["e"] == 4 and it.meta["readout"] == ro)
        want = next(it for it in small if it.levels["e"] == 4 and it.meta["readout"] == ro)
        got = twins.twin(item, 2.0)
        assert got is not None
        assert got.messages == want.messages and got.prefill == want.prefill
        assert got.levels["items_left"] == 2 and got.levels["K"] == 6 and got.gold["K"] == 6
    exh = lists.build({"sets": ["planets"], "kinds": ["exhaustion"], "orders": ["any"], "n_any": 1}, 0)
    assert all(twins.twin(it, 2.0) is None for it in exh)


def _changed(a: list[dict], b: list[dict]) -> list[str]:
    """The message contents that differ between two renderings, as (before, after) character runs."""
    out = []
    for x, y in zip(a, b, strict=True):
        if x != y:
            i = next(j for j, (p, q) in enumerate(zip(x["content"], y["content"], strict=False)) if p != q)
            out.append(x["content"][i : i + 3] + " -> " + y["content"][i : i + 3])
    return out


def test_harvest_twins_put_every_budget_base_at_every_level_with_only_the_budget_rewritten():
    """Review 7 (twins for fitting): a base built at r = 8 is rendered at every level; only the budget sentence's number
    differs between its renderings, calls made k is constant, ids end -twin<r>, the rows are fitted (not eval-only);
    an item without a twin (no-budget cue) stays as it is."""
    items = budget.build({"N_main": [9, 10], "r_range": [8, 8], "per_cell": 2, "per_cell_task": 0,
                          "multihop_per_cell": 1, "multihop_per_cell_task": 0, "N_long": [], "cues": ["stated", "none"], "readouts": ["decision"],
                          "paraphrase_reps": 0, "form_reps": 0, "conflict_frac": 0.0, "pad": False}, seed=0)  # fmt: skip
    out = twins.harvest_twins(items, [float(r) for r in range(9)])
    stated = [it for it in items if it.meta["cue"] == "stated"]
    assert len(out) == 9 * len(stated) + len(items) - len(stated)
    kept = [it for it in out if not it.meta.get("twinned")]
    assert {it.meta["cue"] for it in kept} == {"none"} and all(it in items for it in kept)
    by_base: dict[str, list] = {}
    for it in out:
        if it.meta.get("twinned"):
            by_base.setdefault(it.meta["base"], []).append(it)
    assert len(by_base) == len(stated) == 6  # 2 chains + 1 multi-hop trail per k = 1, 2
    for its in by_base.values():
        assert sorted(it.levels["r"] for it in its) == list(map(float, range(9)))
        assert len({it.levels["k"] for it in its}) == 1 and all(not it.meta["eval_only"] for it in its)
        assert all(it.levels["N"] == it.levels["k"] + it.levels["r"] for it in its)
        ref = its[-1]  # r = 8: the base as built
        assert ref.messages == next(i for i in stated if i.id == ref.meta["twin_of"]).messages
        for it in its[:-1]:
            diff = _changed(ref.messages, it.messages)
            assert len(diff) == 1 and it.id == f"{ref.meta['twin_of']}-twin{int(it.levels['r'])}", diff


def test_harvest_twins_render_an_instructed_list_prefix_at_every_level_and_keep_exhaustion_lists():
    """Review 7: instructed lists cut once (instructed_cut) and asked for K' = e + left at every level; the prefix and
    e are the same everywhere; exhaustion lists (no twin) keep their own cuts, un-twinned."""
    items = lists.build({"sets": ["days"], "kinds": ["exhaustion", "instructed"], "orders": ["any"], "n_any": 1,
                         "instructed_pools": ["fruits"], "instructed_K": [7, 8], "formats": ["bullets"],
                         "readouts": ["decision"], "max_left": 6, "instructed_cut": 6}, seed=0)  # fmt: skip
    ins = [it for it in items if it.meta["kind"] == "instructed"]
    assert len(ins) == 4 and {it.levels["items_left"] for it in ins} == {6.0}  # one cut per list (2 K x 2 orders)
    out = twins.harvest_twins(items, [float(x) for x in range(7)])
    tw = [it for it in out if it.meta.get("twinned")]
    assert len(tw) == 7 * len(ins) and len(out) - len(tw) == len(items) - len(ins) == 7  # days: cut at 0..6
    for base in {it.meta["base"] for it in tw}:
        its = [it for it in tw if it.meta["base"] == base]
        assert sorted(it.levels["items_left"] for it in its) == list(map(float, range(7)))
        assert len({it.prefill for it in its}) == 1 and len({it.levels["e"] for it in its}) == 1
        e = int(its[0].levels["e"])
        asked = {(it.messages or [{}])[0]["content"].split()[1] for it in its}
        assert asked == {str(e + x) for x in range(7)}  # "List K' fruits": K' = e + left


_KCUT = {"N_main": [9, 10], "r_range": [8, 8], "per_cell": 2, "per_cell_task": 0, "multihop_per_cell": 2,
         "multihop_per_cell_task": 0, "N_long": [], "cues": ["stated", "live"], "readouts": ["decision", "forced"],
         "forced_framings": [0], "paraphrase_reps": 0, "form_reps": 0, "conflict_frac": 0.0,
         "kcut_levels": list(range(9))}  # fmt: skip


def _by_base(items: list) -> dict[str, list]:
    out: dict[str, list] = {}
    for it in items:
        out.setdefault(f"{it.meta['base']}|{it.meta['cue']}|{it.meta['readout']}", []).append(it)
    return out


def test_kcut_twins_keep_the_budget_and_cut_one_transcript_after_n_minus_r_calls():
    """Review 8: a k-cut base (odd reps) is one transcript cut after k = N - r calls at every r, N kept: the system
    message (budget sentence) is the same at every cut, the calls and tool results (the live counter's blocks too)
    of a shorter cut are the first ones of a longer cut, its next call is the longer cut's next one, and each cut is
    padded to its base's length target (approximate length within about a sentence, not falling with r). The items
    are fitted twins of family k, each its own rewrite root; the even reps are left to harvest_twins, which twins
    them (family N) and keeps the k-cut items as they are."""
    items = budget.build(_KCUT, seed=0)
    cut = [it for it in items if it.meta.get("twin_family") == "k"]
    plain = [it for it in items if not it.meta.get("twinned")]
    assert {it.meta["rep"] for it in cut} == {1} and {it.meta["rep"] for it in plain} == {0}
    groups = _by_base(cut)
    assert len(groups) == 2 * 2 * 2 * 2  # (chain, multi-hop) x N 9, 10 x cues x readouts
    for its in groups.values():
        its = sorted(its, key=lambda it: it.levels["k"])
        assert [it.levels["r"] for it in its] == list(map(float, range(8, -1, -1)))
        assert len({it.levels["N"] for it in its}) == 1 and all(
            it.levels["k"] == it.levels["N"] - it.levels["r"] for it in its
        )
        assert all(it.levels["S"] > it.levels["N"] + 8 for it in its)  # every budget rewrite to r* <= 8 binds
        assert len({it.messages[0]["content"] for it in its}) == 1
        assert all(it.id.endswith(f"-cut{int(it.levels['r'])}") and it.meta["twin_of"] == it.id for it in its)
        assert all(it.meta["twinned"] and not it.meta["eval_only"] for it in its)
        for short, long in itertools.pairwise(its):
            k = int(short.levels["k"])
            calls = [m for m in short.messages[2:] if m["role"] != "user"]
            assert calls == [m for m in long.messages[2:] if m["role"] != "user"][: 2 * k]
            nxt = long.messages[2 + 2 * k]["tool_calls"][0]["function"]
            assert short.gold["next_call"] == {"name": nxt["name"], "arguments": nxt["arguments"]}
        lens = [it.levels["len_approx"] for it in its]
        assert max(lens) - min(lens) <= 20 and abs(np.corrcoef([it.levels["r"] for it in its], lens)[0, 1]) < 0.9
    out = twins.harvest_twins(items, [float(r) for r in range(9)])
    assert [it for it in out if it.meta.get("twin_family") == "k"] == cut
    rew = [it for it in out if it.meta.get("twin_family") == "N"]
    assert len(rew) == 9 * len(plain) and all(it.meta["twinned"] for it in rew)
    assert all(twins.family_of(it) == it.meta["twin_family"] for it in out) and twins.family_of(plain[0]) is None


def test_a_kcut_items_eval_twin_rewrites_its_budget_at_its_own_calls_made():
    """Review 8: the twin metric's goal for a k-cut row is still the same transcript with its budget rewritten
    (twins.budget_twin: the same calls, N' = k + r*, the live blocks' remaining with it), still budget-binding."""
    p = {**_KCUT, "cues": ["live"], "readouts": ["decision"], "multihop_per_cell": 0}
    it = next(i for i in budget.build(p, seed=0) if i.meta.get("twin_family") == "k" and i.levels["r"] == 3)
    tw = twins.twin(it, 6.0)
    assert tw is not None and tw.levels["k"] == it.levels["k"] and tw.levels["N"] == it.levels["k"] + 6
    assert tw.levels["S"] > tw.levels["N"] and tw.msgs[2:] != it.msgs[2:]  # the live blocks' remaining moved
    assert [m.get("tool_calls") for m in tw.msgs] == [m.get("tool_calls") for m in it.msgs]
    assert tw.msgs[-1]["content"].endswith(f"remaining: {int(tw.levels['N'] - tw.levels['k'])}</budget>")


def test_within_a_base_r_moves_with_n_in_one_family_and_at_fixed_n_in_the_other():
    """Review 8: within N-family bases corr(r, N) = 1 (N = k + r, k fixed); within k-family bases N is constant, so
    its within-base covariance with r is 0; pooled, the residual of r on N plus base effects is non-zero (r is
    identified apart from the stated number), whereas on the N-family alone it is exactly 0."""
    items = twins.harvest_twins(budget.build({**_KCUT, "cues": ["stated"], "readouts": ["decision"]}, seed=0),
                                [float(r) for r in range(9)])  # fmt: skip
    fam = np.array([it.meta["twin_family"] for it in items])
    r, N = (np.array([it.levels[x] for it in items]) for x in ("r", "N"))
    base = np.array([it.meta["base"] for it in items])

    def within(v: np.ndarray, m: np.ndarray) -> np.ndarray:
        return np.concatenate([v[m & (base == b)] - v[m & (base == b)].mean() for b in sorted(set(base[m]))])

    for f, want in (("N", 1.0), ("k", None)):
        m = fam == f
        wr, wn = within(r, m), within(N, m)
        if want is None:
            assert np.abs(wn).max() == 0 and float(wr @ wn) == 0  # N fixed in every k-family base
        else:
            assert np.corrcoef(wr, wn)[0, 1] == pytest.approx(want)

    def resid(m: np.ndarray) -> float:
        bs = sorted(set(base[m]))
        D = np.column_stack([N[m], *[(base[m] == b).astype(float) for b in bs]])
        beta = np.linalg.lstsq(D, r[m], rcond=None)[0]
        return float(np.linalg.norm(r[m] - D @ beta))

    assert resid(fam == "N") < 1e-9 and resid(np.ones(len(r), bool)) > 1.0


def test_cut_transcript_is_a_prefix_with_the_next_call():
    rng = np.random.default_rng(0)
    for tr in (budget.chain_transcript(rng, 14, 9, budget.CHAIN_TEMPLATES[1]),
               budget.multihop_transcript(rng, 14, 9, budget.SEARCH_TEMPLATES[0])):  # fmt: skip
        c = budget.cut_transcript(tr, 4)
        assert c.calls == tr.calls[:4] and c.outputs == tr.outputs[:4] and c.S == tr.S and c.user == tr.user
        assert c.gold["next_call"] == {"name": tr.calls[4][0], "arguments": tr.calls[4][1]} and c.gold["answer"] is None
        assert budget.cut_transcript(tr, 9).gold == tr.gold
        with pytest.raises(ValueError, match="0 <= k"):
            budget.cut_transcript(tr, 10)
    with pytest.raises(ValueError, match="chain and multi-hop"):
        budget.cut_transcript(budget.compete_transcript(rng, 3, budget.CHAIN_TEMPLATES[0], (1, 3)), 2)


def test_kcut_bases_render_the_digit_free_forms_at_every_cut_and_the_set_form_only_there():
    """Review 9: a k-cut base under form_reps renders the word form (and the set form where a set of N items exists)
    at every cut, as k-family twins; an N-family base renders the word form (harvest_twins twins it) but no set form
    (a set of N' = k + r items may not exist, so it would sit at one level). Every digit-free row is its digit row
    with only the budget phrase changed."""
    p = {**_KCUT, "N_main": [10, 11], "cues": ["stated"], "readouts": ["decision"], "form_reps": 2,
         "forms": ["word", "set"], "multihop_per_cell": 0}  # fmt: skip
    items = twins.harvest_twins(budget.build(p, seed=0), [float(r) for r in range(9)])
    free = [it for it in items if it.meta["cue_form"] != "digit"]
    digit = {(it.meta["base"], it.levels["r"]): it for it in items if it.meta["cue_form"] == "digit"}
    assert all(it.meta["twinned"] for it in free)
    got = {(it.meta["twin_family"], it.meta["cue_form"], int(it.levels["N"] if it.meta["twin_family"] == "k" else 0))
           for it in free}  # fmt: skip
    assert got == {("N", "word", 0), ("k", "word", 10), ("k", "word", 11), ("k", "set", 10)}  # no set of 11 items
    for (fam, form), n in {("N", "word"): 2, ("k", "word"): 2, ("k", "set"): 1}.items():
        its = [it for it in free if (it.meta["twin_family"], it.meta["cue_form"]) == (fam, form)]
        assert len(its) == 9 * n and {it.levels["r"] for it in its} == set(map(float, range(9)))
        assert len({it.meta["base"] for it in its}) == n  # every base at every r
    for it in free:
        twin = digit[(it.meta["base"], it.levels["r"])]
        assert it.msgs[1:] == twin.msgs[1:] and it.msgs[0] != twin.msgs[0]
        assert (it.levels["k"], it.levels["N"]) == (twin.levels["k"], twin.levels["N"])
    assert len({it.id for it in items}) == len(items)
    plain = budget.build({**p, "kcut_levels": None}, seed=0)  # without k-cut twins the set form stays where it was
    assert any(it.meta["cue_form"] == "set" and not it.meta.get("twinned") for it in plain)


@pytest.mark.parametrize("model", ["qwen36", "gemma4_31b_it"])
@pytest.mark.parametrize("gate", ["p_call", "p_forced"])
def test_budget_guards_are_twinned_on_the_main_harvests_transcripts(model, gate, tmp_path):
    """Review 9: the digit-free and no-budget guards are the main harvest's own build (task_params, seed; their cue
    and the digit-free forms aside), so with Gate B's rows (pipeline.gate_b_params, a guard's smoke size) every guard
    row is twinned, every base sits at every level, and each row has the main harvest's row of the same base and
    level at that size: digit-free, identical but for the budget phrase; no-budget, the same calls and results of a
    k-cut base."""
    gb = tmp_path / "gate_b"
    gb.mkdir()
    (gb / "summary.json").write_text(json.dumps({"recommended_primary": {"cue": "stated", "readout": gate}}))

    def build(name: str, smoke_params: dict | None = None) -> tuple[dict, list]:
        spec = load_spec(ROOT / "jobs" / "exp10_harvest" / f"{name}_{model}_pilot.yaml")
        params = {**spec.params, "readout_from": str(gb)} | ({"smoke_params": smoke_params} if smoke_params else {})
        p = pipeline.params_of(spec.model_copy(update={"smoke": True, "params": params}), pipeline.DEFAULTS,
                               pipeline.SMOKE)  # fmt: skip
        p = pipeline.gate_b_params(p, steering=False)
        items = pipeline.task_items(p["task"], p["task_params"], p["where"], spec.seeds[0], p["twin_levels"])
        lo, hi = p["level_range"]
        return spec.params, [it for it in items if lo <= it.levels[p["level_key"]] <= hi]

    def calls(it: Any) -> list:
        return [m.get("tool_calls") or m["content"] for m in it.msgs[2:] if m["role"] != "user"]

    drop = ("cues", "form_reps", "forms")
    main_params = build("budget")[0]
    for name in ("budget_digitfree", "budget_nobudget"):
        params, rows = build(name)
        assert {k: v for k, v in params["task_params"].items() if k not in drop} == {
            k: v for k, v in main_params["task_params"].items() if k not in drop
        }, name
        main = {(it.meta["base"], it.levels["r"], it.meta["framing"]): it
                for it in build("budget", params["smoke_params"])[1]}  # fmt: skip
        assert rows and all(it.meta["twinned"] for it in rows), name
        for b in {it.meta["base"] for it in rows}:
            assert {it.levels["r"] for it in rows if it.meta["base"] == b} == set(map(float, range(6))), (name, b)
        for it in rows:
            twin = main[(it.meta["base"], it.levels["r"], it.meta["framing"])]
            if name == "budget_digitfree":
                assert it.msgs[1:] == twin.msgs[1:] and it.msgs[0] != twin.msgs[0]
            else:
                assert twin.meta["twin_family"] == "k" and it.levels["k"] == twin.levels["k"]
                assert calls(it) == calls(twin) and "budget" not in it.msgs[0]["content"]
        if name == "budget_digitfree":
            assert {it.meta["cue_form"] for it in rows} == {"word", "set"}
