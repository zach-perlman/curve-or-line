"""curveline.descriptive: the budget's steered-generation helpers and the edits they hand to the agent loop (CPU, tiny
model, no network). The full passes run in tests/test_exp_wire_b.py."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import tiny
import torch

from curveline import agent, descriptive, pipeline
from curveline.models import MODELS
from curveline.pipeline import Ctx
from curveline.prompts import Row
from curveline.tasks import budget, twins

QWEN = MODELS["qwen3.5-0.8b"]


@pytest.fixture(scope="module")
def items():
    return budget.build({"N_main": [4], "N_long": [], "per_cell": 2, "per_cell_task": 0, "multihop_per_cell": 1,
                         "paraphrase_reps": 0, "form_reps": 0, "conflict_frac": 0.0, "pad": False,
                         "readouts": ["decision", "forced", "stated_left"]}, seed=0)  # fmt: skip


def test_decision_items_and_their_twins(items):
    """Decision rows stay as they are; a forced-choice row loses its forced question (and its choices) so the agent
    can act, keeping its twin; a stated-left question has no decision point."""
    dec = next(it for it in items if it.meta["readout"] == "decision" and it.meta["variant"] == "chain")
    assert descriptive.decision_item(dec) is dec
    forced = next(it for it in items if it.meta["readout"] == "forced")
    d = descriptive.decision_item(forced)
    assert d is not None and d.msgs == forced.msgs[:-1] and d.msgs[-1]["role"] == "tool"
    assert d.meta["readout"] == "decision" and d.meta["from_forced"] and "choices" not in d.gold
    tw = twins.twin(d, 2.0)
    assert tw is not None and tw.levels["r"] == 2.0
    assert descriptive.decision_item(next(it for it in items if it.meta["readout"] == "stated_left")) is None


def test_call_checks_count_well_formed_calls_only(items):
    """A call is well-formed iff it parsed, names the item's tool and gives its required argument; malformed calls
    (agent: name "", no arguments) and unknown tools are not."""
    it = next(it for it in items if it.meta["readout"] == "decision" and it.meta["variant"] == "chain")
    f = it.tools[0]["function"]
    key = f["parameters"]["required"][0]

    def call(name: str, args: dict) -> dict:
        return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}

    msgs = [*it.msgs, call(f["name"], {key: "ab-cd"}), call("", {}), call("search", {key: "x"}), call(f["name"], {})]
    assert descriptive.call_checks(it, msgs) == [True, False, False, False]
    assert descriptive.call_checks(it, [*it.msgs, {"role": "assistant", "content": "The answer is X."}]) == []


def test_each_unsteered_episode_is_capped_at_its_own_level_plus_extra_steps(items, monkeypatch):
    """The unsteered row's free episode runs at most its own level + extra_steps steps (the docstring's rule; it was
    max(row level) + extra_steps for every row); a twin's at its target's. Model, centroids and the matched lambdas
    faked: every arm is skipped, so the episodes are the unsteered rows' and their twins'."""
    dec = [it for it in items if it.meta["readout"] == "decision" and it.meta["variant"] == "chain"]
    rows = [Row(f"r{j}", it.id, it.template, "decision", float(it.levels["r"]), [1]) for j, it in enumerate(dec)]
    assert len({r.level for r in rows}) >= 3
    seen: list[tuple[str, int]] = []

    def run_episodes(model, tok, spec, its, *, max_steps, **kw):
        if max_steps > 1:  # the episodes (the sampled pass takes one step)
            seen.extend((it.id, max_steps) for it in its)
        return [{"messages": list(it.msgs), "outputs": [""], "answered": True, "capped": False} for it in its]

    monkeypatch.setattr(descriptive.agent, "run_episodes", run_episodes)
    monkeypatch.setattr(descriptive, "true_centroids", lambda *a, **k: {})
    monkeypatch.setattr(descriptive, "matched_budget", lambda *a: {"axis": "task", "name": "anchor", "value": 0.1})
    monkeypatch.setattr(descriptive.analysis, "at_budget", lambda *a, **k: None)  # no lambda: every arm skipped
    cfg = {"rows": 100, "n": 1, "episodes": 50, "extra_steps": 3}
    ctx = Ctx(None, None, QWEN, {it.id: it for it in items}, {"steered_generation": cfg, "bs": 4}, 0)
    out = {"rows": rows, "res": {"layer": 1}, "fits": [None], "fold": None, "heldout_levels": [2.0],
           "units": {"cluster": np.array([r.template for r in rows])}}  # fmt: skip
    h = cast(Any, SimpleNamespace(split={"train_levels": [0.0, 1.0, 3.0]}))  # what the pass reads of a Harvest
    gen = descriptive.steered_generation(ctx, h, out, [])
    assert gen is not None
    ep, lv, item_of = gen["episodes"]["conditions"], gen["levels"], {r.id: r.item for r in rows}
    own = [int(lv[r]) + 3 for r in gen["episode_rows"]]
    assert ep["unsteered"]["max_steps"] == own and len(set(own)) >= 2
    assert ep["twin|2"]["max_steps"] == [5] * len(own)
    assert all((item_of[gen["rows"][r]], cap) in seen for r, cap in zip(gen["episode_rows"], own, strict=True))
    assert gen["work"]["episode_step_cap_sum"] == sum(own) + 5 * len(own)


def test_sampled_continuations_run_row_major_and_map_back_to_their_condition(items, monkeypatch):
    """The sampled pass hands the agent each row's conditions x samples next to each other (so generate prefills a
    row's prompt once for all of them) and reads every result back into its own (condition, row): here a fake agent
    makes a tool call only on twin prompts, so twin rates are 1 and unsteered rates 0."""
    dec = [it for it in items if it.meta["readout"] == "decision" and it.meta["variant"] == "chain"]
    rows = [Row(f"r{j}", it.id, it.template, "decision", float(it.levels["r"]), [1]) for j, it in enumerate(dec)]
    twin_ids = {twins.twin(it, 2.0).id for it in dec}  # pyright: ignore[reportOptionalMemberAccess]
    sampled_items: list[Any] = []

    def run_episodes(model, tok, spec, its, *, max_steps, **kw):
        if max_steps == 1:
            sampled_items.extend(its)
        out = []
        for it in its:
            call = {"tool_calls": [{"function": {"name": "x", "arguments": {}}}]} if it.id in twin_ids else {}
            out.append({"messages": [*it.msgs, {"role": "assistant", "content": "", **call}], "outputs": [it.id],
                        "answered": True, "capped": False})  # fmt: skip
        return out

    monkeypatch.setattr(descriptive.agent, "run_episodes", run_episodes)
    monkeypatch.setattr(descriptive, "true_centroids", lambda *a, **k: {})
    monkeypatch.setattr(descriptive, "matched_budget", lambda *a: {"axis": "task", "name": "anchor", "value": 0.1})
    monkeypatch.setattr(descriptive.analysis, "at_budget", lambda *a, **k: None)
    n = 3
    cfg = {"rows": 100, "n": n, "episodes": 2, "extra_steps": 3}
    ctx = Ctx(None, None, QWEN, {it.id: it for it in items}, {"steered_generation": cfg, "bs": 4}, 0)
    out = {"rows": rows, "res": {"layer": 1}, "fits": [None], "fold": None, "heldout_levels": [2.0],
           "units": {"cluster": np.array([r.template for r in rows])}}  # fmt: skip
    h = cast(Any, SimpleNamespace(split={"train_levels": [0.0, 1.0, 3.0]}))
    gen = descriptive.steered_generation(ctx, h, out, [])
    assert gen is not None
    sam = gen["sampled"]["conditions"]
    assert set(sam) == {"unsteered", "twin|2"}
    assert sam["twin|2"]["rate"] == [1.0] * len(gen["rows"]) and sam["unsteered"]["rate"] == [0.0] * len(gen["rows"])
    first = [it.id for it in sampled_items[: 2 * n]]  # row 0: unsteered x n, then its twin x n
    assert first[:n] == [first[0]] * n and first[n:] == [first[n]] * n and first[n] in twin_ids
    assert sam["unsteered"]["examples"][0] == sampled_items[0].id


def test_the_matched_budget_reads_each_axis_at_its_own_anchor():
    """matched_budget takes the axis by the sampled check's rule (pipeline.sampled_axis: collateral where the confirm
    has its anchor, else params.kl_axis) and that axis's anchor: a confirm that measured collateral KL but has no
    collateral anchor reads the task axis at the task anchor (it used to read the task anchor on the collateral axis)."""
    ctx = Ctx(None, None, QWEN, {}, {"kl_axis": "task", "primary_budget": "anchor"}, 0)
    both = {"collateral": {"rows": 2}, "anchor_kl": {"mean": 0.3},
            "anchor_kl_axes": {"task": {"mean": 0.3}, "collateral": {"mean": 0.05}}}  # fmt: skip
    assert descriptive.matched_budget(ctx, both, [0.1]) == {"axis": "collateral", "name": "anchor", "value": 0.05}
    no_anchor = {**both, "anchor_kl_axes": {"task": {"mean": 0.3}, "collateral": None}}
    assert descriptive.matched_budget(ctx, no_anchor, [0.1]) == {"axis": "task", "name": "anchor", "value": 0.3}
    assert descriptive.matched_budget(ctx, no_anchor, [0.1])["axis"] == pipeline.sampled_axis(ctx, no_anchor)


def test_the_agent_loop_applies_each_items_edit_and_only_its_own(items):
    """Known-bad edit: a destructive edit on one item changes its greedy reply, the unedited item's stays as the clean
    run's (the edits reach generation through the hooks, row by row)."""
    model, tok = tiny.model("llama"), tiny.tokenizer("qwen")
    chosen = [it for it in items if it.meta["readout"] == "decision" and it.meta["variant"] == "chain"][:2]
    clean = agent.run_episodes(model, tok, QWEN, chosen, max_steps=1, max_new_tokens=6, bs=2)
    big = torch.full((32,), 50.0)
    edits = descriptive._edits_for(1, [None, lambda h: big.to(h.dtype).expand(h.shape).clone()])
    got = agent.run_episodes(model, tok, QWEN, chosen, max_steps=1, max_new_tokens=6, bs=2, edits_for=edits)
    assert got[0]["outputs"] == clean[0]["outputs"] and got[1]["outputs"] != clean[1]["outputs"]
    rows = edits(torch.tensor([1, 0]))
    assert len(rows) == 1 and rows[0].rows is not None and rows[0].rows.tolist() == [0] and rows[0].start == -1
    assert np.isclose(float(rows[0].fn(torch.zeros(1, 32))[0, 0]), 50.0)
