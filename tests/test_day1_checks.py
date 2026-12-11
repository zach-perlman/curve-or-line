"""Day-1 check helpers on tiny random models: the folded-normal arithmetic (a large spread hides a line's bias from the
mean per-row |error|), the KL share at the readout token against a teacher-forced continuation (and the continuation
KL itself on both paths), the one-position patch sweep and the sampled vs first-token agreement; and run_all end to
end: the RUNBOOK "Day-1 checks" cell executed as written on a small synthetic e2 harvest, and a failing check that is
recorded while the others run."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import tiny
import torch

from curveline import day1_checks, explore, generate, io, models, passes, pipeline, readouts, steer
from curveline.passes import Scope
from curveline.prompts import Row
from curveline.readouts import Readout
from curveline.run import load_spec
from curveline.tasks.base import Item

LAYER = 1
TOK = tiny.tokenizer("qwen")
ROOT = Path(__file__).resolve().parents[1]
QWEN = replace(models.MODELS["qwen3.6-27b"], revision="test")
HARVEST = "runs/explore/exp10_harvest/*_e2_harvest_budget_qwen36"  # the RUNBOOK cell's glob, relative to the checkout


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


def test_spread_rows_is_even_over_levels_and_nested():
    lv = np.repeat([1.0, 3.0, 6.0], [10, 2, 10])
    few, more = (day1_checks.spread_rows(lv, np.arange(22), n, seed=0) for n in (7, 12))
    assert Counter(lv[few].tolist()) == {1.0: 3, 3.0: 2, 6.0: 2} and set(few) <= set(more)
    assert (np.diff(more) > 0).all() and len(day1_checks.spread_rows(lv, np.arange(22), 99)) == 22
    assert Counter(lv[day1_checks.spread_rows(lv, np.flatnonzero(lv != 3.0), 4)].tolist()) == {1.0: 2, 6.0: 2}


def _runbook_cell() -> str:
    """The python block of RUNBOOK "Day-1 checks": the kernel cell that calls run_all."""
    section = (ROOT / "docs" / "RUNBOOK.md").read_text().split("\n### Day-1 checks\n", 1)[1].split("\n## ", 1)[0]
    return section.split("```python\n", 1)[1].split("```", 1)[0]


def _e2_runs(root: Path) -> pipeline.Harvest:
    """What the box holds once day1.yaml has ended, small: an e2 budget harvest (54 short budget-style prompts at r =
    0..8; the committed e2 spec's smoke params through pipeline.build_harvest, as exp10 runs it, on the tiny Llama with
    the Qwen tokenizer, as the wire tests run Qwen keys) and an e2 geometry run naming its candidate layers, under the
    run dirs the RUNBOOK cell globs."""
    items = [
        Item(id=f"b{r}-{j}", task="budget", template=f"t{j % 3}", level_key="r", read=["decision"],
             messages=[{"role": "user", "content": f"You have a budget of {r + j % 4} tool calls; {r} left. Answer."}],
             levels={"r": float(r), "N": float(r + j % 4)}, meta={"base": f"b{r}-{j}"})
        for r in range(9) for j in range(6)
    ]  # fmt: skip
    job = load_spec(ROOT / "jobs" / "explore" / "e2_harvest_budget_qwen36.yaml").model_copy(update={"smoke": True})
    ctx = pipeline.Ctx(tiny.model("llama"), TOK, QWEN, {it.id: it for it in items},
                       pipeline.params_of(job, pipeline.DEFAULTS, pipeline.SMOKE), 0)  # fmt: skip
    h = pipeline.build_harvest(ctx, items)
    hdir = root / "runs/explore/exp10_harvest/20261210-120000_e2_harvest_budget_qwen36"
    hdir.mkdir(parents=True)
    pipeline.save_harvest(hdir, h, items)
    io.write_json(hdir / "manifest.json", {"id": job.id, "model": {"key": QWEN.key}})
    io.write_json(hdir / "done.json", {"status": "ok"})
    gdir = root / "runs/explore/exp11_geometry/20261210-123000_e2_geometry_budget_qwen36"
    io.write_json(gdir / "candidates.json", {"layers": h.layers, "harvest": str(hdir)})
    io.write_json(gdir / "done.json", {"status": "ok"})
    return h


@pytest.fixture
def day1_kernel(tmp_path, monkeypatch):
    """The day-1 kernel on the CPU: cwd at a checkout holding the e2 runs, explore.load giving the tiny model (the wire
    tests' fake models.load), a fresh kernel run dir. Returns (run dir, harvest)."""
    monkeypatch.chdir(tmp_path)
    h = _e2_runs(tmp_path)
    monkeypatch.setattr(models, "load", lambda key, device="cuda", dtype=None: (
        tiny.model("llama"), TOK, replace(models.MODELS[key], revision="test")))  # fmt: skip
    monkeypatch.setattr(explore, "_LOADED", {})
    run_dir = tmp_path / "runs" / "explore" / "20261210-130000_day1checks"
    run_dir.mkdir(parents=True)
    return run_dir, h


def _level(row_id: str) -> float:
    return float(row_id[1:].split("-")[0])  # "b<r>-<j>@decision"


def test_run_all_runs_the_runbook_cell_as_written(day1_kernel):
    """The RUNBOOK cell, executed as written with only RUN_DIR defined (as in a kernel): all five checks run at both
    candidate layers without an error, in order, at the documented sizes (capped by the rows there are), and
    day1_checks.json in the run dir holds the returned dict. (b) and (c) use training-level rows off the target only."""
    run_dir, h = day1_kernel
    ns: dict = {"RUN_DIR": run_dir}
    exec(compile(_runbook_cell(), "RUNBOOK.md Day-1 checks", "exec"), ns)
    out = ns["out"]
    assert out["errors"] == [] and io.read_json(run_dir / "day1_checks.json") == io.jsonable(out)
    assert (out["model"], out["readout"], out["target"], out["layers"]) == ("qwen3.6-27b", "p_call", 4.0, [1, 2])
    labels = ["level_spread", "kl_share/1", "kl_share/2", "patch_sweep/1", "patch_sweep/2", "sampled_agreement",
              "massive_activations/1", "massive_activations/2"]  # fmt: skip
    assert list(out["seconds"]) == labels and all(k in out for k in day1_checks.CHECKS)
    a = out["level_spread"]  # held out 2, 5; extrapolation 8 (the e2 split)
    assert set(a["levels"]) == {"2", "5", "8"} and all(v["n"] == 6 for v in a["levels"].values()) and a["margin"] > 0
    for check in ("kl_share", "patch_sweep"):
        assert {_level(r) for r in out["rows"][check]} == {1.0, 3.0, 6.0, 7.0}  # training levels, not the target
    assert len(out["rows"]["kl_share"]) == len(out["rows"]["patch_sweep"]) == 24  # every such row (< 32, < 64)
    for layer in ("1", "2"):
        b, c, e = (out[k][layer] for k in ("kl_share", "patch_sweep", "massive_activations"))
        assert b["n"] == 24 and 0 < b["share_mean"] <= 1 and b["edit"] == {"arm": "affine", "target": 4.0, "lam": 0.5}
        assert c["positions"] == list(range(-8, 0)) and c["best"] in c["positions"] and c["read_at"] == [-1]
        assert c["goal"] == pytest.approx(float(np.mean(h.values["p_call"][h.levels == 4.0])))
        assert e["n"] == len(h.rows) == 54 and len(e["top_dims"]) == 10 and "n_spikes" in e
    d = out["sampled_agreement"]
    assert d["n_rows"] == len(out["rows"]["sampled_agreement"]) == 48 and d["samples_per_row"] == 8
    assert set(d["by_level"]) == {str(r) for r in range(9)}  # every level, held out included (no centroids)


def test_run_all_records_a_failing_check_and_runs_the_rest(day1_kernel, monkeypatch):
    """A check that raises (here the patch sweep, at every layer) is recorded with its error in its place and in
    errors; the checks after it still run. Inputs day 1 must not use are refused before any check: a held-out target,
    a layer the harvest lacks, a harvest made with another model."""
    run_dir, _ = day1_kernel

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(day1_checks, "patch_sweep", boom)
    model, tok, spec = explore.load("qwen3.6-27b")
    out = day1_checks.run_all(model, tok, spec, HARVEST, [1, 2], run_dir=run_dir, n_kl=4, n_patch=4, n_sampled=3,
                              samples=2, max_new_tokens=3, reply_tokens=3)  # fmt: skip
    assert out["errors"] == ["patch_sweep/1: RuntimeError: boom", "patch_sweep/2: RuntimeError: boom"]
    assert out["patch_sweep"]["2"]["error"] == "RuntimeError: boom" and "boom" in out["patch_sweep"]["2"]["traceback"]
    assert out["sampled_agreement"]["n_rows"] == 3 and set(out["massive_activations"]) == {"1", "2"}
    assert all("error" not in out["kl_share"][k] for k in ("1", "2")) and "error" not in out["level_spread"]
    assert io.read_json(run_dir / "day1_checks.json")["errors"] == out["errors"]
    with pytest.raises(ValueError, match="day 1 never uses held-out centroids"):
        day1_checks.run_all(model, tok, spec, HARVEST, 1, 2.0, run_dir=run_dir)
    with pytest.raises(ValueError, match="harvested layers"):
        day1_checks.run_all(model, tok, spec, HARVEST, [0, 1], run_dir=run_dir)
    with pytest.raises(ValueError, match=r"harvested with qwen3\.6-27b, not gemma-4-31b-it"):
        day1_checks.run_all(model, tok, replace(models.MODELS["gemma-4-31b-it"], revision="test"), HARVEST, 1,
                            run_dir=run_dir)  # fmt: skip


def test_memory_probe_runs_every_enlarged_batch_and_writes_its_file(day1_kernel):
    """memory_probe on the CPU (no memory numbers there): every probe runs without an error at the sizes asked,
    memory_probe.json holds the returned dict, the steered probe runs prompt-shared and not (its speedup recorded),
    and the sizes default to where the jobs set them (pipeline.DEFAULTS, the confirm templates)."""
    run_dir, h = day1_kernel
    model, tok, spec = explore.load("qwen3.6-27b")
    assert day1_checks._probe_sizes(spec) == {"plain": 128, "sampled": 128, "steered": 32, "free": 32,
                                              "conditions": 24}  # fmt: skip
    sizes = {"sampled": 8, "steered": 8, "free": 4, "conditions": 4}
    out = day1_checks.memory_probe(model, tok, spec, HARVEST, run_dir=run_dir, sizes=sizes, long_rows=8,
                                   sampled_tokens=3, steered_tokens=3)  # fmt: skip
    assert out["errors"] == [] and io.read_json(run_dir / day1_checks.PROBE_OUT) == io.jsonable(out)
    assert set(out["probes"]) == {"plain_short", "plain_long", "sampled", "steered_shared", "steered_unshared", "free",
                                  "cache"}  # fmt: skip
    assert out["probes"]["free"] == {"skipped": "no budget chain decision rows in the harvest"}  # e2's toy items
    assert out["probes"]["plain_short"]["batches"] == [len([r for r in h.neutral if r.read_at == -1])]  # one forward
    assert out["probes"]["sampled"]["batches"] == [8] and out["probes"]["sampled"]["rows"] == 8
    assert out["probes"]["steered_shared"]["rows"] == 2 * 7 * 8 and out["steered_speedup"] > 0
    assert all(p["peak_gb"] is None and p["fits"] is None for k, p in out["probes"].items() if k != "free")
    assert out["cap"] == {"skipped": "no CUDA"} and out["gpu_gb"] == 100.0 and out["all_fit"]
