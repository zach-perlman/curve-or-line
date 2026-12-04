import pytest
import tiny
import torch

from curveline.hooks import Edit, absolute, for_rows, forward, pad_left, self_test
from curveline.models import blocks

FAMILIES = ["qwen3_5", "gemma4", "llama", "gemma2", "gemma4_mm"]


def identity(h: torch.Tensor) -> torch.Tensor:
    return h


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("family", FAMILIES)
def test_identity_edit_leaves_logits_bit_identical(family, dtype):
    model = tiny.model(family, dtype)
    ids, mask = tiny.batch()
    clean = forward(model, ids, mask, logit_pos=torch.arange(-4, 0))
    edits = [Edit(layer, identity) for layer in range(len(blocks(model)))]
    edits += [Edit(1, identity, rows=torch.tensor([0, 2]), start=torch.tensor([-3, -5, -1]))]
    same = forward(model, ids, mask, logit_pos=torch.arange(-4, 0), edits=edits)
    assert torch.equal(same.logits, clean.logits)


@pytest.mark.parametrize("family", FAMILIES)
def test_known_vector_injection_reads_back_where_and_only_where_edited(family):
    model = tiny.model(family)
    ids, mask = tiny.batch()
    layer, v = 1, torch.randn(32, generator=torch.Generator().manual_seed(1))
    pos = torch.tensor([-6, -5, -3, -1])  # start = -5: the first read is before the edit
    clean = forward(model, ids, mask, read_layers=[layer, layer + 1], read_pos=pos)
    hit = forward(
        model, ids, mask, read_layers=[layer, layer + 1], read_pos=pos,
        edits=[Edit(layer, lambda h: h + v, rows=torch.tensor([1]), start=-5)],
    )  # fmt: skip
    a, b = clean.acts[layer], hit.acts[layer]
    assert torch.allclose(b[1, 1:], a[1, 1:] + v, atol=1e-6)  # edited row, positions >= start
    assert torch.equal(b[1, 0], a[1, 0])  # before start
    assert torch.equal(b[[0, 2]], a[[0, 2]])  # other rows
    assert torch.equal(hit.logits[[0, 2]], clean.logits[[0, 2]])
    assert not torch.allclose(hit.logits[1], clean.logits[1])
    assert not torch.allclose(hit.acts[layer + 1][1, -1], clean.acts[layer + 1][1, -1])  # it propagates


@pytest.mark.parametrize("family", FAMILIES)
def test_reads_are_block_outputs_as_output_hidden_states_gives_them(family):
    """Layer l = output of block l (after Gemma 4's layer_scalar), = hidden_states[l + 1], for all but the last."""
    model = tiny.model(family)
    ids, mask = pad_left([list(range(20, 29))], pad_id=0)
    n = len(blocks(model))
    out = forward(model, ids, mask, read_layers=range(n), read_pos=torch.arange(9))
    position_ids = torch.arange(9)[None]
    ref = model(input_ids=ids, attention_mask=mask, position_ids=position_ids, output_hidden_states=True)
    for layer in range(n - 1):
        assert torch.allclose(out.acts[layer][0], ref.hidden_states[layer + 1][0].float(), atol=1e-5), layer


@pytest.mark.parametrize("family", FAMILIES)
def test_left_padded_rows_match_their_unpadded_selves(family):
    model = tiny.model(family)
    seqs = [list(range(30, 37)), list(range(40, 52))]
    ids, mask = pad_left(seqs, pad_id=0)
    both = forward(model, ids, mask, read_layers=[1])
    for i, s in enumerate(seqs):
        one = forward(model, *pad_left([s], pad_id=0), read_layers=[1])
        assert torch.allclose(both.logits[i], one.logits[0], atol=1e-4)
        assert torch.allclose(both.acts[1][i], one.acts[1][0], atol=1e-4)


def test_padding_is_never_edited():
    model = tiny.model("llama")
    ids, mask = tiny.batch()
    pads = torch.tensor([0, 1])  # row 0 has 4 padding positions (lengths 7, 11, 9)
    clean = forward(model, ids, mask, read_layers=[0], read_pos=pads)
    hit = forward(model, ids, mask, read_layers=[0], read_pos=pads, edits=[Edit(0, lambda h: h + 100.0)])
    assert torch.equal(hit.acts[0][0], clean.acts[0][0])
    assert not torch.equal(hit.acts[0][1], clean.acts[0][1])  # row 1 has no padding


def test_gemma4_kv_shared_tail_is_read_at_every_position():
    model = tiny.model("gemma4")
    assert model.config.num_kv_shared_layers == 2
    ids, mask = tiny.batch()
    out = forward(model, ids, mask, read_layers=[3], read_pos=torch.arange(-6, 0))
    assert out.acts[3].shape == (3, 6, 32)


def test_edit_shape_and_layer_are_checked():
    model = tiny.model("llama")
    ids, mask = tiny.batch()
    with pytest.raises(ValueError, match="shape"):
        forward(model, ids, mask, edits=[Edit(0, lambda h: h[:, :3])])
    with pytest.raises(ValueError, match="outside"):
        forward(model, ids, mask, edits=[Edit(7, identity)])


def test_absolute_counts_negatives_from_the_prompt_end():
    assert absolute(torch.tensor([-1, 0, 3, -11]), 11).tolist() == [10, 0, 3, 0]


def test_for_rows_renumbers_rows_and_slices_starts():
    e = Edit(2, identity, rows=torch.tensor([1, 4, 5]), start=torch.tensor([-1, -2, -3, -4, -5, -6]))
    (sub,) = for_rows([e], torch.tensor([4, 5]))
    assert sub.rows is not None and sub.rows.tolist() == [0, 1]
    assert isinstance(sub.start, torch.Tensor) and sub.start.tolist() == [-5, -6]
    assert for_rows([e], torch.tensor([0, 2])) == []  # no edited row in this chunk
    mask_rows = Edit(2, identity, rows=torch.tensor([False, True, False]))
    (sub,) = for_rows([mask_rows], torch.tensor([1, 2]))
    assert sub.rows is not None and sub.rows.tolist() == [0]
    with pytest.raises(ValueError, match="positive start"):
        for_rows([Edit(2, identity, start=3)], torch.tensor([0]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("family", FAMILIES)
def test_self_test_passes(family, dtype):
    ids, mask = tiny.batch()
    report = self_test(tiny.model(family, dtype), ids, mask, layer=1)
    assert report["passed"], report
