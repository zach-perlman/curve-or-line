"""hooks.Edit.span (an edit at a few positions only, e.g. one earlier source token) and the public hooks.hooked."""

from __future__ import annotations

import pytest
import tiny
import torch

from curveline import hooks
from curveline.hooks import Edit, for_rows, forward


@pytest.mark.parametrize("family", ["qwen3_5", "gemma4", "llama"])
def test_span_edits_only_its_positions(family):
    model = tiny.model(family)
    ids, mask = tiny.batch()
    v = torch.randn(32, generator=torch.Generator().manual_seed(2))
    pos = torch.tensor([-6, -5, -4, -3, -1])
    clean = forward(model, ids, mask, read_layers=[0], read_pos=pos)
    hit = forward(model, ids, mask, read_layers=[0], read_pos=pos, edits=[Edit(0, lambda h: h + v, start=-5, span=2)])
    d = (hit.acts[0] - clean.acts[0]).norm(dim=-1)  # [batch, 5]
    assert torch.allclose(hit.acts[0][:, 1:3], clean.acts[0][:, 1:3] + v, atol=1e-5)  # -5 and -4: edited
    assert float(d[:, [0, 3, 4]].max()) == 0.0  # before start, and after start + span: untouched at that layer


def test_span_per_row_and_for_rows_keeps_it():
    model = tiny.model("llama")
    ids, mask = tiny.batch()
    v = torch.ones(32)
    e = Edit(0, lambda h: h + v, start=torch.tensor([-3, -2, -4]), span=torch.tensor([1, 2, 3]))
    pos = torch.arange(-5, 0)
    clean = forward(model, ids, mask, read_layers=[0], read_pos=pos).acts[0]
    hit = forward(model, ids, mask, read_layers=[0], read_pos=pos, edits=[e]).acts[0]
    edited = ((hit - clean).abs().amax(-1) > 0.5).int()
    assert edited.tolist() == [[0, 0, 1, 0, 0], [0, 0, 0, 1, 1], [0, 1, 1, 1, 0]]
    sub = for_rows([e], torch.tensor([2, 0]))[0]
    assert isinstance(sub.start, torch.Tensor) and isinstance(sub.span, torch.Tensor)
    assert sub.start.tolist() == [-4, -3] and sub.span.tolist() == [3, 1]


def test_span_must_be_positive():
    model = tiny.model("llama")
    ids, mask = tiny.batch()
    with pytest.raises(ValueError, match="span"):
        forward(model, ids, mask, edits=[Edit(0, lambda h: h, start=-2, span=0)])


def test_hooked_is_the_public_context_manager():
    model = tiny.model("llama")
    ids, mask = tiny.batch()
    with hooks.hooked(model, [], read_layers=[1], read_pos=torch.full((ids.shape[0], 1), -1)) as acts:
        model(input_ids=ids, attention_mask=mask)
    ref = forward(model, ids, mask, read_layers=[1])
    assert torch.allclose(acts[1], ref.acts[1], atol=1e-6)
    assert hooks._hooked is hooks.hooked
