"""curveline.descriptive (review 9): the budget's steered-generation helpers and the edits they hand to the agent
loop (CPU, tiny model, no network). The full passes run in tests/test_exp_wire_b.py."""

from __future__ import annotations

import numpy as np
import pytest
import tiny
import torch

from curveline import agent, descriptive
from curveline.models import MODELS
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
