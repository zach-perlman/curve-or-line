"""Forks (cache.Job.forks; passes.measure_many and prefix_reads, fork on): a readout's appended variants run on copies
of the cache after the prompt's suffix (or a rendering's tail) instead of one whole suffix forward per variant. Against
the per-variant path (fork off, the earlier code path) and the whole-prompt references, on tiny random models on CPU
in fp32: left-padded prefix groups of mixed lengths, suffixes / tails of mixed lengths, forks of 1-3 tokens (the 0-100
report's "1".."9" and "1", "0"; an opening's prefixes), edited and unedited members, edits with and without a span,
a tight memory budget (fork sub-batches) and an out-of-memory retry."""

from __future__ import annotations

import numpy as np
import pytest
import test_cache as tc
import test_cache_passes as tp
import test_prefix_reads as tr
import tiny
import torch

from curveline import cache, passes, prefix_reads, readouts, steer
from curveline.cache import Job
from curveline.hooks import Edit
from curveline.passes import Scope

FAMILIES = ["llama", "qwen3_5", *[pytest.param(f, marks=pytest.mark.slow) for f in ("gemma4", "gemma2")]]
FORKS = ((31,), (32, 33), (34,), (35, 36, 37))  # one, two and three tokens: right-padded in one fork forward
FORK_POS = ((-1,), (-2, -1), (-1,), (-3, -1))
TOK = tiny.tokenizer("qwen")


def _old_jobs(seqs: list[list[int]], s: int) -> list[Job]:
    """The per-variant jobs: prompt + fork as ids, suffix s + len(fork), logits at the prompt's last token and the
    fork positions (the earlier measure_many layout)."""
    return [Job(q + list(f), suffix=s + len(f), logit_pos=(-1 - len(f), *p))
            for q in seqs for f, p in zip(FORKS, FORK_POS, strict=True)]  # fmt: skip


def _shifted(conds: list, n_forks: int) -> list:
    """The conditions for the per-variant jobs: job j is prompt j // n_forks with its fork appended, so starts move
    back by the fork's length."""

    def wrap(c):
        if c is None:
            return None

        def edits(j: int) -> list[Edit]:
            k = len(FORKS[j % n_forks])
            return [Edit(e.layer, e.fn, start=e.start - k, span=e.span) for e in c(j // n_forks)]

        return edits

    return [wrap(c) for c in conds]


@pytest.mark.parametrize("scenario", ["scope3", "source4"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("mem", [None, 3 * 2**20, 10**6])  # 1e6: some groups cannot give each job two members
def test_fork_logits_match_per_variant_jobs(family, scenario, mem):
    model = tiny.model(family)
    d = model.config.get_text_config().hidden_size
    s, _, start, span, _ = tc.SCENARIOS[scenario]
    layers = (0, 1) if span is not None else (1, 2)  # a source edit below the tiny Gemma 4's KV-shared tail
    seqs = tc._seqs()
    conds = tc._conds(d, start, span, layers)
    jobs = [Job(q, suffix=s, logit_pos=(-1,), forks=FORKS, fork_pos=FORK_POS) for q in seqs]
    F, C = len(FORKS), len(conds)
    new = torch.full((len(seqs), C + 1, F, 2, tiny.VOCAB), float("nan"))
    first = torch.full((len(seqs), C + 1, tiny.VOCAB), float("nan"))
    kw = {"prefill_bs": 2, "solo_tokens": 40, "mem_bytes": mem}
    per_chunk = []
    for ch in cache.run(model, jobs, conds, pad_id=0, **kw):
        per_chunk.append((len(ch.jobs), len(ch.conds)))
        assert ch.forks is not None and ch.fork_clean is not None
        J, cs = torch.as_tensor(ch.jobs), torch.as_tensor(ch.conds)
        new[J[:, None], cs[None, :] + 1] = ch.forks.cpu()
        new[J, 0] = ch.fork_clean.cpu()
        first[J[:, None], cs[None, :] + 1] = ch.logits[:, :, 0].cpu()
        first[J, 0] = ch.clean[:, 0].cpu()
    old = torch.full_like(new, float("nan"))
    old_first = torch.full_like(first, float("nan"))
    ojobs = _old_jobs(seqs, s)
    for ch in cache.run(model, ojobs, _shifted(conds, F), pad_id=0, **kw):
        for r, j in enumerate(ch.jobs.tolist()):
            i, f = divmod(j, F)
            for b, c in enumerate(ch.conds.tolist()):
                old[i, c + 1, f, : len(FORK_POS[f])] = ch.logits[r, b, 1:].cpu()
                old_first[i, c + 1] = ch.logits[r, b, 0].cpu()
            old[i, 0, f, : len(FORK_POS[f])] = ch.clean[r, 1:].cpu()
            old_first[i, 0] = ch.clean[r, 0].cpu()
    for f, p in enumerate(FORK_POS):  # padded positions repeat the fork's last
        old[:, :, f, len(p) :] = old[:, :, f, len(p) - 1 : len(p)]
    assert not torch.isnan(new).any() and not torch.isnan(old).any()
    if family in ("llama", "qwen3_5"):  # the budgets are sized for these models' caches (the Gemmas' differ)
        if mem == 10**6:  # some groups ran job by job (one job, several conditions per chunk), the others as groups
            assert any(j == 1 and c >= 2 for j, c in per_chunk) and any(j == 2 for j, _ in per_chunk)
        else:
            assert max(j for j, _ in per_chunk) == 2
    assert float((new.log_softmax(-1) - old.log_softmax(-1)).abs().max()) < 1e-4
    assert float((first.log_softmax(-1) - old_first.log_softmax(-1)).abs().max()) < 1e-4
    # against one uncached forward per condition over prompt + fork: the fork path is exact, not just self-consistent
    ref = tc._uncached(model, [Job(q + list(FORKS[1]), suffix=s + 2, logit_pos=FORK_POS[1]) for q in seqs],
                       _shifted_one(conds, 2))  # fmt: skip
    got = new[:, 1:, 1]  # the conditions' logits at fork 1 (two tokens) [n, C, 2, V]
    assert float((got.log_softmax(-1) - ref.log_softmax(-1)).abs().max()) < 1e-4
    moved = (new[:, 1:6] - new[:, :1]).abs().amax(dim=(0, 2, 3, 4))
    assert bool((moved > 1e-3).all()), "the edits must reach the forks, or the comparison is vacuous"


def _shifted_one(conds: list, k: int) -> list:
    return [None if c is None else (lambda i, c=c: [Edit(e.layer, e.fn, start=e.start - k, span=e.span)
                                                   for e in c(i)]) for c in conds]  # fmt: skip


def test_fork_stage_halves_on_out_of_memory(monkeypatch):
    model = tiny.model("llama")
    d = model.config.get_text_config().hidden_size
    seqs = tc._seqs()[:3]
    conds = tc._conds(d, -3, None)[:3]
    jobs = [Job(q, suffix=3, logit_pos=(-1,), forks=FORKS, fork_pos=FORK_POS) for q in seqs]
    ref = [ch.forks for ch in cache.run(model, jobs, conds, pad_id=0, prefill_bs=3, mem_bytes=10**12)]
    real, sizes = cache.select, []

    def select(c, rows):  # only the fork stage selects (the suffix stage expands): refuse more than 12 fork rows
        sizes.append(len(rows))
        if len(rows) > 12:
            raise torch.cuda.OutOfMemoryError("fake")
        return real(c, rows)

    monkeypatch.setattr(cache, "select", select)
    got = [ch.forks for ch in cache.run(model, jobs, conds, pad_id=0, prefill_bs=3, mem_bytes=10**12)]
    assert sizes[:3] == [3 * 4 * len(FORKS), 24, 12] and max(sizes[2:]) == 12
    assert len(got) == len(ref) and all(a is not None and b is not None and torch.allclose(a, b, atol=1e-5)
                                        for a, b in zip(got, ref, strict=True))  # fmt: skip
    with pytest.raises(ValueError, match="fork positions"):
        list(cache.run(model, [Job(seqs[0], suffix=2, forks=((5,),), fork_pos=((-2,),))], [], pad_id=0))


# ---------------------------------------------------------------------------------------------------------------
# passes.measure_many: fork on vs off (and vs the whole-prompt path)
# ---------------------------------------------------------------------------------------------------------------


def _many(model, rows, ros, fn_ofs, fork: bool, fork_min: int = 1) -> list[dict]:
    clean_probe = lambda lp, idx: lp[:, :3].double().cpu().numpy()  # noqa: E731
    return passes.measure_many(model, TOK, rows, fn_ofs, ros=ros, layer=tp.LAYER, kl=True, read_layers=[tp.LAYER, 2],
                               keep=True, probe=clean_probe, bs=4, fork=fork, fork_min=fork_min)  # fmt: skip


@pytest.mark.parametrize("family", FAMILIES)
def test_measure_many_forks_match_per_variant(family):
    model = tiny.model(family)
    rows = tp._rows()
    d = model.config.get_text_config().hidden_size
    digits = readouts.digit_readout(TOK, 100)
    mix = [digits, tp._p_open(), tp._p_call(), tp._p_check(), readouts.digit_readout(TOK, 29)]
    ros = [mix[i % len(mix)] for i in range(len(rows))]
    u = torch.randn(d, generator=torch.Generator().manual_seed(3))
    plain = steer.add_fn(u.numpy(), 1.5)
    scope = Scope(((0, steer.add_fn(u.numpy(), 0.8)), (1, steer.add_fn(u.numpy(), -0.5))), back=2)
    source = [Scope(((0, steer.add_fn(u.numpy(), 2.0)),), at=r.read_at - 5, span=1) for r in rows]
    fn_ofs = [lambda i: plain, lambda i: scope, lambda i: source[i], lambda i: None if i % 2 else plain,
              lambda i: None]  # fmt: skip
    new = _many(model, rows, ros, fn_ofs, fork=True)
    old = _many(model, rows, ros, fn_ofs, fork=False)
    for a, b in zip(new, old, strict=True):
        assert tp.close(a["value"], b["value"], 1e-5) and tp.close(a["mass"], b["mass"], 1e-6)
        assert tp.close(a["kl"], b["kl"], 2e-6) and np.array_equal(a["top1"], b["top1"])
        assert all(tp.close(a["acts"][ly], b["acts"][ly], 1e-4) for ly in (tp.LAYER, 2))
        assert tp.close(a["probe"], b["probe"], 1e-4) and tp.close(a["lp"], b["lp"], 1e-4)
    assert float(np.max(new[0]["kl"])) > 1e-3 and np.isfinite(new[0]["value"]).all()
    dv = np.abs(new[2]["value"] - new[4]["value"])  # the source edit moves the 0-100 reports read through forks
    assert float(dv[[i for i, ro in enumerate(ros) if ro is digits]].max()) > 1e-3


def test_measure_many_forks_match_whole_prompts(monkeypatch):
    model = tiny.model("qwen3_5")
    rows = tp._rows()
    ros = [readouts.digit_readout(TOK, 100) if i % 2 else tp._p_open() for i in range(len(rows))]
    d = model.config.get_text_config().hidden_size
    fn = steer.add_fn(np.ones(d) / np.sqrt(d), 2.0)
    fn_ofs = [lambda i: fn, lambda i: Scope(((0, fn),), at=rows[i].read_at - 4, span=1)]

    def go() -> list[dict]:
        return passes.measure_many(model, TOK, rows, fn_ofs, ros=ros, layer=tp.LAYER, kl=True, bs=4, fork=True,
                                   fork_min=1)  # fmt: skip

    new, old = tp.both(monkeypatch, go)
    for a, b in zip(new, old, strict=True):
        assert tp.close(a["value"], b["value"], 1e-5) and tp.close(a["kl"], b["kl"], 2e-6)
        assert tp.close(a["mass"], b["mass"], 1e-6)


# ---------------------------------------------------------------------------------------------------------------
# prefix_reads: fork on vs off
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("sizes", [{"bs": 2, "max_rows": 5, "max_cols": 6}, {"bs": 8, "max_rows": 64, "max_cols": 32},
                                   {"bs": 3, "max_rows": 64, "max_cols": 32, "mem_bytes": 2**20}])  # fmt: skip
@pytest.mark.parametrize("fork_min", [1, cache.FORK_MIN_SUFFIX])
def test_prefix_reads_forks_match_per_variant_rows(family, sizes, fork_min):
    model = tiny.model(family)
    ros = tr._ros()
    seqs, kind, rec = tr._records()
    rs = [ros[k] for k in kind]
    new = prefix_reads.read(model, TOK, seqs, rs, rec, fork=True, fork_min=fork_min, **sizes)
    old = prefix_reads.read(model, TOK, seqs, rs, rec, fork=False, **sizes)
    assert new.cached and new.forked and old.cached and not old.forked and old.tokens["fork"] == 0
    for a, b, s, ro in zip(new.probs, old.probs, seqs, rs, strict=True):
        assert a.shape == b.shape
        assert float(np.abs(a - b).max()) < 1e-6 and np.allclose(a, b, rtol=1e-4, atol=1e-10)
        if ro.name == "digits":  # and against the whole rendering, read variant by variant (next_probs)
            ref = readouts.next_probs(model, TOK, [s], ro, bs=1)[0]
            assert float(np.abs(a - ref).max()) < 1e-6
    assert np.allclose(new.values, old.values, atol=1e-5, equal_nan=True)
    assert np.allclose(new.mass, old.mass, atol=1e-6, equal_nan=True)
    assert new.tokens["prefix"] == old.tokens["prefix"] and 0 < new.tokens["fork"] < new.tokens["suffix"]
    assert new.tokens["suffix"] < old.tokens["suffix"]
    perf = prefix_reads.new_perf(True)
    prefix_reads.add_perf(perf, new)
    assert perf["fork"] is True and perf["tokens"]["fork"] == new.tokens["fork"]
    prefix_reads.add_perf(perf, old)
    assert perf["fork"] is False


def test_fork_switch_defaults_from_the_environment(monkeypatch):
    model = tiny.model("llama")
    ros = tr._ros()
    seqs, kind, rec = tr._records()
    rs = [ros[k] for k in kind]
    monkeypatch.setattr(cache, "FORK", False)
    off = prefix_reads.read(model, TOK, seqs, rs, rec)
    monkeypatch.setattr(cache, "FORK", True)
    on = prefix_reads.read(model, TOK, seqs, rs, rec)
    assert not off.forked and on.forked and off.tokens["fork"] == 0 < on.tokens["fork"]
    assert prefix_reads.new_perf(True)["fork"] is None
