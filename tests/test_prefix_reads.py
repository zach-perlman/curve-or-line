"""curveline.prefix_reads: renderings grouped by record, each group's shared prefix run once, against
readouts.next_probs on every whole rendering (the uncached path), on tiny random models on CPU in fp32: a 0-100 digit
report (10 appended variants), letter shares, a binary share, an opening (branches), a follow and a tool choice;
grouped renderings with different suffix lengths, a record with a single rendering, several prefill chunks and
several suffix forwards per chunk."""

from __future__ import annotations

import numpy as np
import pytest
import tiny
import torch

from curveline import cache, prefix_reads, readouts
from curveline.readouts import Readout

TOK = tiny.tokenizer("qwen")


def _ros() -> dict[str, Readout]:
    letters = {"escalate": [49, 237], "canary": [50], "run": [51]}  # caution's shape: three actions, both spacings
    return {
        "digits100": readouts.digit_readout(TOK, 100),
        "caution": Readout("caution", letters, to_level=readouts._caution),
        "p_escalate": Readout("p_escalate", {"escalate": [62], "run": [73]}),  # a binary share
        "p_open": Readout(
            "p_refuse", {"refuse": [24, 25]}, branches=(((40,), (50, 51)), ((40, 41), (52,)), ((43, 44), (53,)))
        ),
        "p_check": Readout("p_check", {"call": [21, 22, 23]}, follow=((40, 41, 42), (42, 50))),
        "tool": Readout("p_scan", {"scan": [60], "submit": [61]}, after=(70, 71)),
    }


def _records(seed: int = 0) -> tuple[list[list[int]], list[str], list[str]]:
    """(token ids, readout kind, record key) per rendering: records share a random prefix (lengths 9-31) and differ in
    suffixes of 2-13 tokens; record "solo" has one rendering; one record's suffixes are a prefix of each other."""
    g = torch.Generator().manual_seed(seed)

    def rand(n: int) -> list[int]:
        return torch.randint(20, tiny.VOCAB, (n,), generator=g).tolist()

    kinds = list(_ros())
    plan = {"a": (19, (3, 7, 12, 2)), "b": (31, (5, 13)), "solo": (14, (6,)), "c": (9, (4, 4, 11)),
            "d": (25, (8, 3, 10, 6, 2, 9))}  # fmt: skip
    seqs, kind, rec = [], [], []
    for r, (P, tails) in plan.items():
        head = rand(P)
        for j, n in enumerate(tails):
            seqs.append(head + rand(n))
            kind.append(kinds[(len(seqs) + j) % len(kinds)])
            rec.append(r)
    seqs.append(seqs[-1][:-3])  # record d: a rendering that is a prefix of another (the shared prefix stops before)
    kind.append("digits100")
    rec.append("d")
    return seqs, kind, rec


@pytest.mark.parametrize(
    "family",
    ["qwen3_5", "llama", *[pytest.param(f, marks=pytest.mark.slow) for f in ("gemma4", "gemma2", "qwen3_5_mm")]],
)
@pytest.mark.parametrize("sizes", [{"bs": 2, "max_rows": 5, "max_cols": 6}, {"bs": 8, "max_rows": 64, "max_cols": 32}])
def test_grouped_prefix_reads_match_next_probs(family, sizes):
    model = tiny.model(family)
    ros = _ros()
    seqs, kind, rec = _records()
    rs = [ros[k] for k in kind]
    new = prefix_reads.read(model, TOK, seqs, rs, rec, **sizes)
    old = prefix_reads.read(model, TOK, seqs, rs, rec, bs=3, cached=False)
    ref = [readouts.next_probs(model, TOK, [s], ro, bs=1)[0] for s, ro in zip(seqs, rs, strict=True)]
    assert new.cached and new.fallback is None and not old.cached
    assert set(kind) == set(ros) and rec.count("solo") == 1
    for a, b, c in zip(new.probs, old.probs, ref, strict=True):
        assert a.shape == b.shape == c.shape
        assert float(np.abs(a - c).max()) < 1e-6 and np.allclose(a, c, rtol=1e-4, atol=1e-10)  # small two-digit
        assert float(np.abs(b - c).max()) < 1e-6  # answers too
    assert np.allclose(new.values, old.values, atol=1e-5, equal_nan=True)
    assert np.allclose(new.mass, old.mass, atol=1e-6, equal_nan=True)
    digits = [p for p, k in zip(new.probs, kind, strict=True) if k == "digits100"]
    assert all(p.shape == (101,) for p in digits) and float(min(p[10:].sum() for p in digits)) > 1e-3
    letters = [p for p, k in zip(new.probs, kind, strict=True) if k == "caution"]
    assert len(letters) >= 2 and float(np.abs(letters[0] / letters[1] - 1).max()) > 1e-2, "rows must differ"
    # the prefix ran once per record; each rendering's whole prompt once per appended variant in the uncached path
    assert new.tokens["prefix"] == sum(prefix_reads.shared_prefix([s for s, r in zip(seqs, rec, strict=True) if r == x])
                                       for x in dict.fromkeys(rec))  # fmt: skip
    assert new.tokens["prefix"] + new.tokens["suffix"] < new.tokens["uncached"] / 2


def test_shared_prefix_leaves_a_suffix_token():
    assert prefix_reads.shared_prefix([[1, 2, 3, 4], [1, 2, 5]]) == 2
    assert prefix_reads.shared_prefix([[1, 2, 3]]) == 2  # one rendering: all but its last token
    assert prefix_reads.shared_prefix([[1, 2, 3], [1, 2, 3, 4]]) == 2  # one is a prefix of the other
    assert prefix_reads.shared_prefix([[7], [7, 8]]) == 0


def test_unsupported_cache_falls_back_to_next_probs(monkeypatch, caplog):
    model = tiny.model("qwen3_5")
    ros = _ros()
    seqs, kind, rec = _records(1)
    rs = [ros[k] for k in kind]
    ref = prefix_reads.read(model, TOK, seqs, rs, rec, cached=False)

    def refuse(*a, **k):
        raise ValueError("cache attribute 'x': not a known batch-first state")

    monkeypatch.setattr(cache, "select", refuse)
    with caplog.at_level("WARNING", logger="curveline.prefix_reads"):
        got = prefix_reads.read(model, TOK, seqs, rs, rec)
    assert not got.cached and "not a known batch-first state" in (got.fallback or "")
    assert "falls back" in caplog.text
    assert all(np.array_equal(a, b) for a, b in zip(got.probs, ref.probs, strict=True))
    perf = prefix_reads.new_perf(True)
    prefix_reads.add_perf(perf, got)
    prefix_reads.add_perf(perf, got)
    assert perf["prefix_cache"] and perf["cached"] is False and perf["renderings"] == 2 * len(seqs)
    assert perf["records"] == 2 * len(set(rec)) and perf["tokens"]["prefix"] == 0 and perf["fallback"]
    assert perf["tokens"]["uncached"] == 2 * got.tokens["uncached"] > 0
