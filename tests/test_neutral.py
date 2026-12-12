from __future__ import annotations

import re
from dataclasses import replace

import numpy as np
import pytest
import tiny
import torch

from curveline import hooks, passes, prompts
from curveline.models import MODELS
from curveline.tasks import neutral as NT


def test_neutral_prompts():
    items = NT.build()
    texts = [i.msgs[0]["content"] for i in items]
    assert len(items) == 100 and len(set(texts)) == 100 and len({i.id for i in items}) == 100
    banned = re.compile(
        r"budget|tool call|how many|\blist\b|confiden|\bsure\b|refus|\bcount(s|ing|ed)?\b|remaining|\bleft\b", re.I
    )
    assert not [t for t in texts if banned.search(t)]
    assert {i.task for i in items} == {"neutral"} and all(i.template.startswith("neutral:") for i in items)
    assert items == NT.build()


@pytest.mark.parametrize(
    ("family", "kind", "key"), [("qwen3_5", "qwen", "qwen3.8-27b"), ("gemma4", "gemma4", "gemma-4-31b-it")]
)
def test_neutral_reference_reads_every_position_from_one_forward_per_prompt(family, kind, key):
    """The neutral reference (16 read positions per prompt) runs one forward per prompt: its reads and logits are the
    numbers of one forward per row (the old path), exactly when each forward holds one prompt, and within rounding
    when prompts are batched with padding."""
    model, tok, spec = tiny.model(family), tiny.tokenizer(kind), replace(MODELS[key], revision="t")
    rows = prompts.neutral_rows(tok, spec, prompts.neutral_items(spec, 6), positions=16)
    assert len(rows) > 6 * 8 and len({tuple(r.ids) for r in rows}) == 6
    layers = [0, 2]
    calls: list[int] = []
    real = hooks.forward

    def counting(*a, **k):
        calls.append(a[1].shape[0])
        return real(*a, **k)

    hooks.forward = counting
    try:
        one = passes.measure(model, tok, rows, read_layers=layers, keep=True, bs=1)
        batched = passes.measure(model, tok, rows, read_layers=layers, keep=True, bs=8, max_bs=128)
    finally:
        hooks.forward = real
    assert calls == [1] * 6 + [6]  # one forward per prompt, then all six prompts in one forward
    for i, r in enumerate(rows):  # the old path: one forward per row, its read position only
        ids, mask = hooks.pad_left([r.ids], 0)
        old = real(model, ids, mask, read_layers=layers, read_pos=torch.tensor([[r.read_at]]))
        for ly in layers:
            assert np.array_equal(one["acts"][ly][i], old.acts[ly][0, 0].numpy())
            # batched BLAS paths differ by ~2e-5 on many-core CPUs (the 128-core box)
            assert np.allclose(batched["acts"][ly][i], old.acts[ly][0, 0].numpy(), rtol=1e-4, atol=1e-4)
        assert torch.equal(one["lp"][i], old.logits[0].log_softmax(-1))
        assert torch.allclose(batched["lp"][i], old.logits[0].log_softmax(-1), atol=1e-4)
