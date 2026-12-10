"""curveline.cache: cached-prefix condition batches against one uncached hooks.forward per condition (tiny models)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import tiny
import torch

from curveline import cache, hooks
from curveline.cache import Job
from curveline.hooks import Edit
from curveline.prompts import Row

FAMILIES = ["qwen3_5", "gemma4", "gemma2", "llama", "qwen3_5_mm", "gemma4_mm"]
LENGTHS = (14, 33, 21, 27, 18, 45)  # > the tiny Gemmas' sliding window; 45 > solo_tokens below: prefilled alone
APPENDED = [7, 8, 9]
# scenario -> (suffix, logit_pos, edit start, edit span, appended): decision read; the last-3-token edit scope; a
# follow readout (read position + 3 appended tokens, logits at both); an edit at an earlier source token only
SCENARIOS = {
    "decision": (1, (-1,), -1, None, []),
    "scope3": (3, (-1,), -3, None, []),
    "follow4": (4, (-4, -1), -4, None, APPENDED),
    "source4": (4, (-1,), -4, 1, []),
}


def _seqs(seed: int = 0) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(20, tiny.VOCAB, (n,), generator=g).tolist() for n in LENGTHS]


def _project(u, coord: float, lam: float):
    """The affine / random arms' form: h + lam (coord - h.u) u."""
    return lambda h: h + lam * (coord - h @ u)[:, None] * u


def _span(B, point, lam: float):
    """The curve arm's form: h + lam ((point - h) B^T) B."""
    return lambda h: h + lam * ((point - h) @ B.T) @ B


def _add(v, alpha: float):
    return lambda h: h + alpha * v


def _fns(d: int) -> list:
    """Edit families of the arms (projection on a direction, on a span, replacement, additive), fp32 torch."""
    g = torch.Generator().manual_seed(0)
    u = torch.randn(d, generator=g)
    u /= u.norm()
    B = torch.linalg.qr(torch.randn(d, 3, generator=g))[0].T.contiguous()
    pt = 2 * torch.randn(d, generator=g)
    return [_project(u, 3.0, 0.5), _project(u, -2.0, 1.0), _span(B, pt, 0.35),
            lambda h: 0.25 * h + 0.75 * pt, _add(u, 2.0)]  # fmt: skip


def _conds(d: int, start: int, span: int | None, layers: tuple[int, int] = (1, 2)) -> list:
    """Conditions as passes will build them: one fn for every job, a fn that differs by job (additive by level), no
    edit (None), an identity edit, and edits at two layers at once (the pick runs several layers in one batch)."""
    a, b = layers
    fns = _fns(d)
    v = torch.randn(d, generator=torch.Generator().manual_seed(1))
    by_job = [_add(v, 0.5), _add(v, -1.0)]
    out: list = [lambda i, f=f: [Edit(a, f, start=start, span=span)] for f in fns]
    out.append(lambda i: [Edit(b, by_job[i % 2], start=start, span=span)])
    out.append(None)
    out.append(lambda i: [Edit(a, lambda h: h, start=start, span=span)])
    out.append(lambda i: [Edit(a, fns[0], start=start, span=span), Edit(b, fns[2], start=start, span=span)])
    return out


IDENTITY = 7  # index of the identity condition in _conds


def _uncached(model, jobs, conds):
    """[n_jobs, C, P, V] logits: one hooks.forward per condition over all jobs (the uncached path)."""
    ids, mask = hooks.pad_left([list(j.ids) for j in jobs], 0)
    pos = torch.tensor(jobs[0].logit_pos)
    out = []
    for c in conds:
        edits = []
        for i in range(len(jobs)):
            for e in (c(i) or []) if c is not None else []:
                edits.append(Edit(e.layer, e.fn, rows=torch.tensor([i]), start=e.start, span=e.span))
        out.append(hooks.forward(model, ids, mask, edits=edits, logit_pos=pos).logits)
    return torch.stack(out, 1)


def _cached(model, jobs, conds, **kw):
    n, C = len(jobs), len(conds)
    got = torch.full((n, C, len(jobs[0].logit_pos), tiny.VOCAB), math.nan)
    clean = torch.full((n, len(jobs[0].logit_pos), tiny.VOCAB), math.nan)
    seen = np.zeros((n, C), int)
    for ch in cache.run(model, jobs, conds, pad_id=0, **kw):
        got[torch.as_tensor(ch.jobs)[:, None], torch.as_tensor(ch.conds)[None, :]] = ch.logits.cpu()
        clean[torch.as_tensor(ch.jobs)] = ch.clean.cpu()
        seen[np.ix_(ch.jobs, ch.conds)] += 1
        ident = torch.as_tensor(ch.conds == IDENTITY)
        if bool(ident.any()):  # identity edit vs the clean member of the same forward: equal up to the rounding of
            # the member's batch position (CPU GEMM edge tiles, ~1e-8 here; bit-equal in most layouts)
            assert float((ch.logits[:, ident] - ch.clean[:, None]).abs().max()) < 1e-5
            assert float(ch.kl()[:, ident].max()) < 1e-9
    assert (seen == 1).all(), "every (job, condition) exactly once"
    return got, clean


def _close_acts(got: torch.Tensor, ref: torch.Tensor, rtol: float = 1e-5) -> bool:
    """Block outputs equal up to fp32 rounding at their own scale: max |got - ref| <= rtol x max |ref|. Prefix and
    suffix run different kernels (and the tiny Gemmas scale blocks by layer_scalar), so a fixed atol is too tight
    where activations are large and too loose where they are small."""
    return float((got - ref).abs().max()) <= rtol * float(ref.abs().max())


def _jobs(scenario: str) -> list[Job]:
    s, pos, _, _, app = SCENARIOS[scenario]
    return [Job(q + app, suffix=s, logit_pos=pos) for q in _seqs()]


@pytest.mark.parametrize("scenario", list(SCENARIOS))
@pytest.mark.parametrize("family", FAMILIES)
def test_cached_conditions_match_one_uncached_forward_each(family, scenario):
    model = tiny.model(family)
    d = model.config.get_text_config().hidden_size
    _, _, start, span, _ = SCENARIOS[scenario]
    # a source-token edit reaches later tokens only through later layers' keys / values: edit at layer 0, since the
    # tiny Gemma 4's layers 2-3 reuse layers 0-1's keys / values (KV-shared tail) and so never see a layer-1 edit
    layers = (0, 1) if span is not None else (1, 2)
    jobs, conds = _jobs(scenario), _conds(d, start, span, layers)
    ref = _uncached(model, jobs, conds).log_softmax(-1)
    # small groups, one long job alone, a tight memory budget: several condition chunks per group
    got, clean = _cached(model, jobs, conds, prefill_bs=2, solo_tokens=40, mem_bytes=3 * 2**20)
    got = got.log_softmax(-1)
    assert float((got - ref).abs().max()) < 1e-4
    moved = (got[:, :5] - clean.log_softmax(-1)[:, None]).abs().amax(dim=(0, 2, 3))
    assert bool((moved > 1e-3).all()), "the edits must move the logits, or the comparison is vacuous"


@pytest.mark.parametrize("family", ["qwen3_5", "gemma4"])
def test_bf16_cached_path_close_to_uncached(family):
    model = tiny.model(family, torch.bfloat16)
    d = model.config.get_text_config().hidden_size
    jobs, conds = _jobs("decision"), _conds(d, -1, None)
    ref = _uncached(model, jobs, conds).log_softmax(-1)
    got, _ = _cached(model, jobs, conds, prefill_bs=3)
    assert float((got.log_softmax(-1) - ref).abs().max()) < 0.05


@pytest.mark.parametrize("family", ["qwen3_5", "gemma4", "llama"])
def test_reads_under_edits_match_uncached(family):
    model = tiny.model(family)
    d = model.config.get_text_config().hidden_size
    jobs = _jobs("scope3")
    conds = _conds(d, -3, None)[:3]
    ids, mask = hooks.pad_left([list(j.ids) for j in jobs], 0)
    pos = torch.tensor([-3, -1])
    for ch in cache.run(model, jobs, conds, pad_id=0, read_layers=[1, 2], read_pos=(-3, -1), prefill_bs=4):
        for c_local, c in enumerate(ch.conds):
            edits = [Edit(e.layer, e.fn, rows=torch.tensor([int(i)]), start=e.start)
                     for i in range(len(jobs)) for e in conds[c](i)]  # fmt: skip
            ref = hooks.forward(model, ids, mask, edits=edits, read_layers=[1, 2], read_pos=pos).acts
            for ly in (1, 2):  # rtol 1e-5 of the reads' scale (the tiny Gemma 4: 3.3e-5 at max |h| ~5 measured)
                assert _close_acts(ch.acts[ly][:, c_local], ref[ly][ch.jobs])
        clean = hooks.forward(model, ids, mask, read_layers=[1], read_pos=pos).acts[1]
        assert _close_acts(ch.clean_acts[1], clean[ch.jobs])


LONG_PREFIX, LONG_SUFFIX = (10, 70, 35, 109), 140  # prefixes off the 64-token grid; suffix > 2 chunks, > 8 windows


@pytest.mark.parametrize("span", [1, None])
@pytest.mark.parametrize("family", ["qwen3_5", "gemma4_w16"])
def test_long_suffix_from_an_early_source_token(family, span):
    """The box's source-token condition recomputes ~0.8-1.7k tokens after the digit. Tiny analogue: a 140-token suffix
    after prefixes of 10..109 tokens: Qwen3.5's DeltaNet runs it in 64-token chunks from the cached recurrent / conv
    state (chunk boundaries off the prefix's), Gemma 4 (16-token window) attends across the prefix-suffix boundary and
    then only inside the suffix. Logits at the end and at the edited token, and reads, against one uncached forward per
    condition."""
    model = tiny.model(family)
    d = model.config.get_text_config().hidden_size
    g = torch.Generator().manual_seed(5)
    seqs = [torch.randint(20, tiny.VOCAB, (p + LONG_SUFFIX,), generator=g).tolist() for p in LONG_PREFIX]
    pos = (-LONG_SUFFIX, -70, -1)
    jobs = [Job(q, suffix=LONG_SUFFIX, logit_pos=pos, read_pos=pos) for q in seqs]
    conds = _conds(d, -LONG_SUFFIX, span, (0, 1))  # layer 0: below the tiny Gemma 4's KV-shared tail
    ref = _uncached(model, jobs, conds).log_softmax(-1)
    got, clean = _cached(model, jobs, conds, prefill_bs=2, solo_tokens=100)
    got = got.log_softmax(-1)
    assert float((got - ref).abs().max()) < 1e-4
    moved = (got[:, :5] - clean.log_softmax(-1)[:, None]).abs().amax(dim=(0, 3))  # [condition, position]
    assert bool((moved[:, 0] > 1e-3).all()), "the edits must move the logits, or the comparison is vacuous"
    if span is None:  # an edit on the whole suffix reaches its end (a one-token edit 140 tokens back barely does in
        assert bool((moved[:, -1] > 1e-3).all())  # the tiny Gemma 4, uncached too: 0 at 40 back, 7.5e-8 at 60)
    ids, mask = hooks.pad_left(seqs, 0)
    for ch in cache.run(model, jobs, conds[:2], pad_id=0, read_layers=[1, 3], prefill_bs=2):
        for c_local, c in enumerate(ch.conds):
            edits = [Edit(e.layer, e.fn, rows=torch.tensor([i]), start=e.start, span=e.span)
                     for i in range(len(jobs)) for e in conds[c](i)]  # fmt: skip
            acts = hooks.forward(model, ids, mask, edits=edits, read_layers=[1, 3], read_pos=torch.tensor(pos)).acts
            for ly in (1, 3):  # 140 tokens through 4 layers: the uncached path alone vs in a padded batch already
                # differs by up to 2.4e-4 at scale 9.4 (tiny Gemma 4, layer 3), so rtol 1e-4 rather than 1e-5
                assert _close_acts(ch.acts[ly][:, c_local], acts[ly][ch.jobs], rtol=1e-4)


@pytest.mark.parametrize("family", ["qwen3_5", "gemma4"])
def test_expand_copies_are_independent_of_the_prefix_cache(family):
    """transformers 5.x writes linear-attention states in place and grows K/V by concatenation: stepping the prefix
    cache itself changes it (the hazard), stepping copies from expand never does."""
    model = tiny.model(family)
    ids, mask = hooks.pad_left(_seqs()[:3], 0)
    base = cache.prefill(model, ids[:, :-1], mask[:, :-1])
    before = [t.clone() for layer in base.layers for t in cache._states(layer)]
    a, _ = cache.step(model, cache.expand(base, 2), ids[:, -1:].repeat_interleave(2, 0), mask.repeat_interleave(2, 0))
    b, _ = cache.step(model, cache.expand(base, 2), ids[:, -1:].repeat_interleave(2, 0), mask.repeat_interleave(2, 0))
    after = [t for layer in base.layers for t in cache._states(layer)]
    assert torch.equal(a, b)
    assert len(before) == len(after) and all(torch.equal(x, y) for x, y in zip(before, after, strict=True))
    first, _ = cache.step(model, base, ids[:, -1:], mask)
    again, _ = cache.step(model, base, ids[:, -1:], mask)  # the same cache object, already holding the last token
    assert not torch.equal(first, again)


def test_batch_size_follows_the_memory_budget():
    model = tiny.model("qwen3_5")
    d = model.config.get_text_config().hidden_size
    jobs, conds = _jobs("decision"), _conds(d, -1, None)
    ids, mask = hooks.pad_left([list(jobs[0].ids)], 0)
    one_row = cache.cache_bytes(cache.prefill(model, ids[:, :-1], mask[:, :-1]))
    tight = list(cache.run(model, jobs, conds, pad_id=0, prefill_bs=2, mem_bytes=1))
    assert all(len(ch.conds) == 1 for ch in tight)  # the floor: one condition (plus clean) per job
    loose = list(cache.run(model, jobs, conds, pad_id=0, prefill_bs=2, mem_bytes=10**12, max_batch=12))
    assert all(len(ch.jobs) * (len(ch.conds) + 1) <= 12 for ch in loose)
    assert max(len(ch.conds) for ch in loose) == 12 // 2 - 1
    assert one_row > 0


def test_clean_only_run_and_input_checks():
    model = tiny.model("llama")
    jobs = _jobs("decision")
    chunks = list(cache.run(model, jobs, [], pad_id=0))
    assert sum(len(ch.jobs) for ch in chunks) == len(jobs) and all(ch.logits.shape[1] == 0 for ch in chunks)
    ids, mask = hooks.pad_left([list(j.ids) for j in jobs], 0)
    ref = hooks.forward(model, ids, mask).logits
    for ch in chunks:
        assert torch.allclose(ch.clean[:, 0], ref[ch.jobs], atol=2e-5)
    with pytest.raises(ValueError, match="inside the suffix"):
        list(cache.run(model, jobs, [lambda i: [Edit(1, lambda h: h, start=-2)]], pad_id=0))
    with pytest.raises(ValueError, match="within the sequence"):
        list(cache.run(model, [Job([5, 6], suffix=3)], [], pad_id=0))
    with pytest.raises(ValueError, match="outside the suffix"):
        list(cache.run(model, [Job([5, 6, 7], suffix=1, logit_pos=(-2,))], [], pad_id=0))


# ---------------------------------------------------------------------------------------------------------------
# API level: the calls passes.measure / steer_eval will make (rows, per-row edit fns, readout sums, KL vs clean)
# ---------------------------------------------------------------------------------------------------------------


def _rows() -> list[Row]:
    """Decision rows (read_at -1) and anchor rows (read_at -3: edit from an earlier token, readout at the last)."""
    out = []
    for i, ids in enumerate(_seqs(2)):
        read_at = -1 if i % 3 else -3
        out.append(Row(f"r{i}", f"it{i}", f"t{i % 2}", "decision", float(i % 3), ids, read_at))
    return out


def _measure_old(model, rows, fn_of, layer, cand, clean_lp):
    """passes.measure's semantics on hooks.forward: rows padded together, one Edit per distinct fn from each row's
    read position, readout = candidate share at the last position, KL against separately computed clean log-probs."""
    ids, mask = hooks.pad_left([r.ids for r in rows], 0)
    groups: dict[int, list[int]] = {}
    for i in range(len(rows)):
        if fn_of(i) is not None:
            groups.setdefault(id(fn_of(i)), []).append(i)
    start = torch.tensor([r.read_at for r in rows])
    edits = [Edit(layer, fn_of(js[0]), rows=torch.tensor(js), start=start) for js in groups.values()]  # pyright: ignore[reportArgumentType]
    lp = hooks.forward(model, ids, mask, edits=edits).logits.log_softmax(-1)
    p = lp.exp()
    value = (p[:, cand[0]].sum(-1) / p[:, cand[0] + cand[1]].sum(-1)).numpy()
    kl = (p * (lp - clean_lp)).sum(-1).clamp_min(0).numpy()
    return value, kl


@pytest.mark.parametrize("family", ["qwen3_5", "gemma4"])
def test_api_like_passes_measure(family):
    model = tiny.model(family)
    d = model.config.get_text_config().hidden_size
    rows, layer = _rows(), 1
    cand = ([21, 22, 23], [30, 31])
    fns = _fns(d)
    level_fns = {q: _add(torch.ones(d) / math.sqrt(d), 2.0 * (q - 1.0)) for q in (0.0, 1.0, 2.0)}  # additive
    fn_ofs = [lambda i, f=f: f for f in fns[:4]] + [lambda i: level_fns[rows[i].level], lambda i: None]
    # cached path: one Job per row (suffix from its read position), one Cond per fn_of, readout + KL from each chunk
    jobs = [Job(r.ids, suffix=-r.read_at, logit_pos=(-1,)) for r in rows]

    def cond(f):
        def edits(i: int) -> list[Edit] | None:
            fn = f(i)
            return None if fn is None else [Edit(layer, fn, start=rows[i].read_at)]

        return edits

    conds = [cond(f) for f in fn_ofs]
    value = np.full((len(conds), len(rows)), math.nan)
    kl = np.full((len(conds), len(rows)), math.nan)
    for ch in cache.run(model, jobs, conds, pad_id=0, prefill_bs=3, mem_bytes=2 * 2**20):
        p = ch.logits[:, :, 0].softmax(-1)
        v = p[..., cand[0]].sum(-1) / p[..., cand[0] + cand[1]].sum(-1)
        value[np.ix_(ch.conds, ch.jobs)] = v.T.cpu().numpy()
        kl[np.ix_(ch.conds, ch.jobs)] = ch.kl()[:, :, 0].T.cpu().numpy()
    ids, mask = hooks.pad_left([r.ids for r in rows], 0)
    clean_lp = hooks.forward(model, ids, mask).logits.log_softmax(-1)
    for c, f in enumerate(fn_ofs):
        v_old, kl_old = _measure_old(model, rows, f, layer, cand, clean_lp)
        assert np.allclose(value[c], v_old, atol=1e-5)
        assert np.allclose(kl[c], kl_old, atol=2e-6)  # the uncached path's KL is an fp32 sum (floor ~1e-7)
    assert np.all(kl[-1] < 1e-9)  # the no-edit condition: the clean member, up to batch-position rounding
    assert np.all(kl[:4].max(1) > 1e-4)


def test_out_of_memory_halves_the_conditions_per_forward(monkeypatch):
    model = tiny.model("llama")
    d = model.config.get_text_config().hidden_size
    jobs, conds = _jobs("decision")[:2], _conds(d, -1, None)
    real = cache.step
    sizes: list[int] = []

    def step(model, big, suffix_ids, mask, **kw):
        sizes.append(suffix_ids.shape[0])
        if suffix_ids.shape[0] > 6:  # pretend anything above 6 members does not fit
            raise torch.cuda.OutOfMemoryError("fake")
        return real(model, big, suffix_ids, mask, **kw)

    monkeypatch.setattr(cache, "step", step)
    got, _ = _cached(model, jobs, conds, prefill_bs=2, mem_bytes=10**12)
    ref = _uncached(model, jobs, conds)
    assert float((got.log_softmax(-1) - ref.log_softmax(-1)).abs().max()) < 1e-4
    assert sizes[0] == 2 * (len(conds) + 1) and max(s for s in sizes if s <= 6) <= 6


@pytest.mark.parametrize("family", ["qwen3_5", "gemma4"])
def test_no_prefix_jobs_and_per_job_read_positions(family):
    """An edit at the first token leaves no prefix to share (the whole sequence is the suffix); jobs with different
    read positions are grouped apart and read where each asks."""
    model = tiny.model(family)
    seqs = _seqs()[:3]
    f = _fns(model.config.get_text_config().hidden_size)[0]
    jobs = [Job(q, suffix=len(q), logit_pos=(-1,), read_pos=(-1,)) for q in seqs]
    jobs += [Job(q, suffix=3, logit_pos=(-1,), read_pos=(-3,)) for q in seqs]
    conds = [lambda j: [Edit(1, f, start=-len(jobs[j].ids) if j < 3 else -3)]]
    for ch in cache.run(model, jobs, conds, pad_id=0, read_layers=[2], prefill_bs=2):
        for r, j in enumerate(ch.jobs):
            ids, mask = hooks.pad_left([list(jobs[j].ids)], 0)
            e = [Edit(1, f, start=conds[0](j)[0].start)]
            pos = torch.tensor([jobs[j].read_pos[0]])
            ref = hooks.forward(model, ids, mask, edits=e, read_layers=[2], read_pos=pos)
            assert torch.allclose(ch.logits[r, 0, 0].log_softmax(-1), ref.logits[0].log_softmax(-1), atol=1e-4)
            assert torch.allclose(ch.acts[2][r, 0], ref.acts[2][0], atol=1e-4)
