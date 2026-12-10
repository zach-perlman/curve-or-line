"""Day-1 check helpers on tiny random models: the folded-normal arithmetic (a large spread hides a line's bias from the
mean per-row |error|), the KL share at the readout token against a teacher-forced continuation (and the continuation
KL itself on both paths), the one-position patch sweep and the sampled vs first-token agreement."""

from __future__ import annotations

import math

import numpy as np
import pytest
import tiny
import torch

from curveline import day1_checks, generate, passes, readouts, steer
from curveline.passes import Scope
from curveline.prompts import Row
from curveline.readouts import Readout

LAYER = 1
TOK = tiny.tokenizer("qwen")


def _rows(n: int = 8) -> list[Row]:
    g = torch.Generator().manual_seed(0)
    lengths = (14, 22, 19, 27, 16, 25, 21, 18)[:n]
    seqs = [torch.randint(20, tiny.VOCAB, (k,), generator=g).tolist() for k in lengths]
    return [Row(f"r{i}", f"it{i}", f"t{i % 2}", "decision", float(i % 4), s, -1) for i, s in enumerate(seqs)]


def test_a_large_spread_hides_a_biased_line_from_the_mean_absolute_error():
    """With within-level SD 8X, a line biased by 2X raises the mean per-row |error| by only ~0.2X (folded normal),
    checked against readouts.target_error on simulated rows."""
    X = 1.0
    rise = day1_checks.mean_error_inflation(2 * X, 8 * X)
    assert 0.19 < rise < 0.21
    assert day1_checks.folded_mean(0.0, 1.0) == pytest.approx(math.sqrt(2 / math.pi))
    assert day1_checks.folded_mean(5.0, 0.0) == 5.0
    rng = np.random.default_rng(0)
    table = {"levels": [4.0], "mean": [10.0], "sd": [8.0], "n": [1]}
    lv = np.full(400_000, 4.0)
    unbiased = readouts.target_error(10.0 + 8 * X * rng.standard_normal(len(lv)), lv, table)
    biased = readouts.target_error(10.0 + 2 * X + 8 * X * rng.standard_normal(len(lv)), lv, table)
    assert float(biased.mean() - unbiased.mean()) == pytest.approx(rise, abs=0.03)
    assert float(biased.mean() - unbiased.mean()) < X  # the bias stays inside the margin: "line enough"


def test_level_spread_reports_sd_against_the_margin():
    values = np.array([0.0, 2.0, 4.0, 10.0, 10.0, 7.0])
    levels = np.array([1.0, 1.0, 1.0, 4.0, 4.0, 7.0])
    out = day1_checks.level_spread(values, levels, {1.0: 0.5, 4.0: 1.0, 7.0: 1.0})
    assert out["1"]["sd"] == pytest.approx(2.0) and out["1"]["sd_over_margin"] == pytest.approx(4.0)
    assert out["1"]["error_rise_over_margin"] == pytest.approx(day1_checks.mean_error_inflation(1.0, 2.0) / 0.5)
    assert out["4"]["sd"] == 0.0 and out["4"]["error_rise_over_margin"] == pytest.approx(2.0)  # no spread: all of it
    assert out["7"]["sd"] is None and out["7"]["n"] == 1


@pytest.mark.parametrize("cached", [True, False])
def test_continuation_kl_reads_the_readout_token_and_the_reply(monkeypatch, cached):
    """The readout-token KL equals measure's last-position KL; an edit from the read position on reaches the reply's
    tokens; an edit on the read token alone leaves a smaller continuation KL; no edit, no KL."""
    monkeypatch.setattr(passes, "USE_CACHE", cached)
    model = tiny.model("qwen3_5")
    rows = _rows(6)
    conts = passes.replies(model, TOK, rows, tokens=5, end=[])
    assert all(len(c) == 5 for c in conts)
    d = model.config.get_text_config().hidden_size
    fn = steer.add_fn(np.ones(d) / math.sqrt(d), 3.0)
    one = Scope(((LAYER, fn),), at=-1, span=1)
    out = passes.continuation_kl(model, TOK, rows, conts, [lambda i: fn, lambda i: one, lambda i: None], layer=LAYER)
    clean = passes.measure(model, TOK, rows, keep=True)["lp"]
    ref = passes.measure(model, TOK, rows, layer=LAYER, fn_of=lambda i: fn, clean=clean)["kl"]
    assert np.allclose(out[0]["first"], ref, atol=1e-5)
    assert np.allclose(out[1]["first"], ref, atol=1e-5)
    assert (out[0]["rest"] > 0).all() and (out[0]["rest"] > out[1]["rest"]).all()
    assert np.allclose(out[0]["rest_sum"], 5 * out[0]["rest"])
    assert (out[2]["first"] == 0).all() and (out[2]["rest"] == 0).all()


def test_kl_share_and_swap_kl():
    model = tiny.model("qwen3_5")
    rows = _rows(4)
    conts = passes.replies(model, TOK, rows, tokens=4, end=[])
    d = model.config.get_text_config().hidden_size
    fn = steer.add_fn(np.ones(d) / math.sqrt(d), 3.0)
    out = day1_checks.kl_share(model, TOK, rows, conts, lambda i: fn, layer=LAYER)
    share = np.array(out["share"])
    assert ((share > 0) & (share < 1)).all() and 0 < out["share_mean"] < 1
    assert out["mean_kl_per_continuation_token"] > 0
    same = passes.swap_kl(model, TOK, rows, rows, conts)  # the prompt "rewritten" to itself: no KL
    assert np.allclose(same["first"], 0, atol=1e-9) and np.allclose(same["rest"], 0, atol=1e-9)
    other = [Row(r.id, r.item, r.template, r.read, r.level, [21, *r.ids[1:]], -1) for r in rows]
    diff = passes.swap_kl(model, TOK, rows, [other[0], None, other[2], None], conts)
    assert diff["first"][0] > 0 and math.isnan(diff["first"][1])


def test_patch_sweep_one_position_at_a_time():
    """Position -1 of the sweep is the edit at the read token alone, i.e. measure's edit from the read position on
    (decision rows: the prompt's last token); every position is reported."""
    model = tiny.model("qwen3_5")
    rows = _rows(8)
    ro = Readout("p_call", {"call": [21, 22, 23]})
    ros = [ro] * len(rows)
    acts = passes.harvest(model, TOK, rows, [LAYER], {})[0][LAYER]
    shifts = day1_checks.centroid_shifts(acts, np.array([r.level for r in rows]), 3.0)
    assert np.allclose(shifts[3.0], 0)
    out = day1_checks.patch_sweep(model, TOK, rows, ros, shifts, layer=LAYER, positions=4, goal=0.9)
    assert out["positions"] == [-4, -3, -2, -1] and len(out["delta"]) == 4 and out["best"] in out["positions"]
    lv = np.array([r.level for r in rows])
    plain = {q: steer.add_fn(shifts[q], 1.0) for q in shifts}
    v0 = passes.measure(model, TOK, rows, ros=ros)["value"]
    v1 = passes.measure(model, TOK, rows, ros=ros, layer=LAYER, fn_of=lambda i: plain[float(lv[i])])["value"]
    assert out["delta"][-1] == pytest.approx(float(np.mean(v1 - v0)), abs=1e-6)


def test_sampled_agreement_counts_first_and_any_label_tokens():
    """With a near-greedy temperature every sample starts with the row's argmax token, so a label set holding each
    row's argmax gives rate_first 1; ids come back with special tokens intact (generate_ids)."""
    model = tiny.model("qwen3_5")
    rows = _rows(4)
    top = passes.measure(model, TOK, rows, keep=True)["lp"].argmax(-1).tolist()
    ro = Readout("p_call", {"call": sorted(set(top))})
    out = day1_checks.sampled_agreement(model, TOK, rows, [ro] * len(rows), end=[], n=3, max_new_tokens=3,
                                        temperature=1e-4, seed=1)  # fmt: skip
    assert out["rate_first"] == [1.0] * 4 and out["rate_any"] == [1.0] * 4
    assert len(out["p_first"]) == 4 and set(out["by_level"]) == {"0", "1", "2", "3"}
    ids = generate.generate_ids(model, TOK, [r.ids for r in rows], max_new_tokens=3, end=[top[0]])
    assert ids[0] == [[]]  # cut before the first end id


def test_generate_ids_match_the_decoded_text():
    model = tiny.model("qwen3_5")
    rows = _rows(3)
    ids = generate.generate_ids(model, TOK, [r.ids for r in rows], max_new_tokens=4, end=[])
    text = generate.generate(model, TOK, [r.ids for r in rows], max_new_tokens=4)
    assert [TOK.decode(x[0], skip_special_tokens=True) for x in ids] == [t[0] for t in text]


def test_massive_activations_flag_a_dimension_hundreds_of_times_the_median():
    """Check (e): a dimension with |value| ~500x the median at the read token is the top dimension and flags
    "massive"; the reference rows carry the same spike, which spike_whitener counts. A plain layer flags nothing."""
    rng = np.random.default_rng(0)
    plain = rng.normal(size=(200, 64))
    spiky = plain.copy()
    spiky[:, 7] = 400 + 5 * rng.normal(size=200)  # a massive activation: large mean and large spread
    ref = rng.normal(size=(1000, 64))
    ref[:, 7] *= 50
    out = day1_checks.massive_activations({3: spiky, 5: plain}, {3: ref, 5: rng.normal(size=(1000, 64))})
    assert out["3"]["top_dims"][0] == 7 and out["3"]["ratio"][0] > 100 and out["3"]["massive"]
    assert out["3"]["n_spikes"] >= 1 and out["3"]["spike_dims"][0] == 7 and len(out["3"]["top_dims"]) == 10
    assert not out["5"]["massive"] and out["5"]["n_spikes"] == 0 and out["5"]["ratio"][0] < 5
    assert "n_spikes" not in day1_checks.massive_activations({3: spiky})["3"]
