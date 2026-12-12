"""curveline.pipeline: rows and read positions, splits, matched-KL analysis, planted lines, layer rule, and one hooked
steering pass on a tiny model (CPU, no network)."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import tiny
import torch

from curveline import analysis, chat, geometry, io, passes, pipeline, prompts, readouts, report, stats, steer
from curveline.models import MODELS
from curveline.run import JobSpec, load_spec
from curveline.tasks import budget, confidence, linepos, neutral
from curveline.tasks.base import Item

FIX = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parents[1]
QWEN = replace(MODELS["qwen3.8-27b"], revision="t")
GEMMA2 = replace(MODELS["gemma-2-9b"], revision="t")


def _budget_items(n: int = 6) -> list[Item]:
    p = {
        "N_main": [3, 4],
        "N_long": [],
        "per_cell": 1,
        "per_cell_task": 0,
        "multihop_per_cell": 0,
        "cues": ["stated"],
        "readouts": ["decision"],
        "paraphrase_reps": 0,
        "form_reps": 0,
        "conflict_frac": 0.0,
        "pad": False,
    }
    return prompts.select(budget.build(p, 0), {"meta.regime": "budget"})[:n]


def test_rows_end_at_the_readout_and_point_at_the_read():
    tok = tiny.tokenizer("gemma2")
    it = linepos.build({"path": FIX / "prose_mini.txt", "widths": [30], "chunk_chars": 150, "min_words": 10}, 0)[0]
    rows = prompts.make_rows(tok, GEMMA2, [it], level_key="r")
    full = chat.encode(tok, GEMMA2, it.text or "")
    pos = chat.locate(tok, GEMMA2, it.text or "", it.markers)
    for i, r in enumerate(rows[:5]):
        assert r.read_at == -1 and r.ids == full[: pos[r.read] + 1]
        assert r.level == it.gold["pos_levels"]["r"][i] and r.cov["c"] == it.gold["pos_levels"]["c"][i]
    binned = prompts.make_rows(tok, GEMMA2, [it], level_key="r", level_bin=5, level_range=[0, 9])
    assert {r.level for r in binned} <= {0.0, 5.0}

    tok = tiny.tokenizer("qwen")
    item = _budget_items(1)[0]
    (digit,) = prompts.make_rows(tok, QWEN, [item], read="digit")
    (decision,) = prompts.make_rows(tok, QWEN, [item], read="decision")
    assert digit.ids == decision.ids and decision.read_at == -1 and digit.read_at < -1
    assert str(int(item.levels["N"])) in tok.decode(digit.ids[digit.read_at])
    with pytest.raises(ValueError, match="no read"):
        prompts.make_rows(tok, QWEN, [item], read="nope")


def test_splits_hold_out_levels_and_split_items():
    rows = [
        prompts.Row(f"i{j}@{lv}", f"i{j}", f"t{j % 3}", "decision", float(lv), [1])
        for lv in range(9)
        for j in range(10)
    ]
    rows = [replace(r, item=f"{r.item}-{r.level}") for r in rows]  # one item per row
    s = prompts.splits(rows, extrap="max", dev_frac=0.3, seed=0)
    assert s["heldout_levels"] == [1.0, 4.0] and s["extrap_level"] == 8.0  # 7 would lie outside the fit range
    assert s["train_levels"] == [0.0, 2.0, 3.0, 5.0, 6.0, 7.0]
    assert not (s["train"] & (s["heldout"] | s["extrap"])).any() and (s["dev"] ^ s["test"]).all()
    assert s["dev"].sum() == 27  # 3 of 10 items per level
    t = prompts.splits(rows, dev_by="template", dev_frac=0.3, seed=0)
    dev_t = {r.template for r, d in zip(rows, t["dev"], strict=True) if d}
    assert len(dev_t) == 1 and not any(r.template in dev_t for r, d in zip(rows, t["test"], strict=True) if d)
    few = [prompts.Row(f"r{i}", f"i{i}", "t", "decision", float(i % 6), [1]) for i in range(12)]
    clash = replace(few[0], level=1.0)  # the same row id at a training level (0) and a held-out level (1)
    with pytest.raises(ValueError, match="both train and held-out"):
        prompts.splits([*few, clash])
    # budget: r = 0 is a stop switch, set aside before the split: train 1, 3, 4, 6, 7; held out 2, 5; extrap 8
    d = prompts.splits(rows, extrap="max", descriptive=[0], dev_frac=0.3, seed=0)
    assert d["train_levels"] == [1.0, 3.0, 4.0, 6.0, 7.0] and d["heldout_levels"] == [2.0, 5.0]
    assert d["extrap_level"] == 8.0 and d["descriptive_levels"] == [0.0] and d["descriptive"].sum() == 10
    assert not (d["descriptive"] & (d["train"] | d["heldout"] | d["extrap"])).any()
    assert (d["descriptive"] | d["train"] | d["heldout"] | d["extrap"]).all() and (d["dev"] ^ d["test"]).all()
    assert not s["descriptive"].any() and s["descriptive_levels"] == []  # none asked: nothing set aside


def test_a_rotation_re_derives_the_masks_of_the_same_harvest(tmp_path):
    """params.split.heldout (budgets' rotation B: 3, 6): pipeline.rotate re-derives train / held-out from the same
    rows; dev / test, the extrapolation and the descriptive levels stay as harvested; load_harvest applies it, and the
    record names the override; prompts.splits takes the same rotation at harvest time with the same dev / test."""
    rows = [prompts.Row(f"b{j}@{lv}", f"b{j}@{lv}", f"t{j % 3}", "decision", float(lv), [1])
            for lv in range(9) for j in range(10)]  # fmt: skip
    units = np.array([r.id.split("@")[0] for r in rows])  # bases span levels
    split = prompts.splits(rows, extrap="max", descriptive=[0], dev_frac=0.3, seed=0, units=units)
    h = pipeline.Harvest(rows, [], [0], {0: np.zeros((len(rows), 2))}, {0: np.zeros((1, 2))}, {}, split)
    assert pipeline.rotate(h, None) is h and "rotation" not in split
    b = pipeline.rotate(h, [3, 6])
    s = b.split
    assert s["train_levels"] == [1.0, 2.0, 4.0, 5.0, 7.0] and s["heldout_levels"] == [3.0, 6.0]
    assert set(h.levels[s["train"]].tolist()) == {1.0, 2.0, 4.0, 5.0, 7.0}
    assert set(h.levels[s["heldout"]].tolist()) == {3.0, 6.0}
    for k in ("dev", "test", "extrap", "descriptive"):
        assert (s[k] == split[k]).all(), k  # never redrawn
    assert s["extrap_level"] == 8.0 and s["descriptive_levels"] == [0.0]
    assert s["rotation"] == {"heldout": [3.0, 6.0], "harvest_heldout": [2.0, 5.0]}
    assert pipeline.split_record(s)["heldout_override"] == [3.0, 6.0]
    assert pipeline.split_record(split)["heldout_override"] is None
    assert b.dial().split["heldout_levels"] == [3.0, 6.0] and 0.0 not in b.dial().levels
    with pytest.raises(ValueError, match="dial levels"):
        pipeline.rotate(h, [8])
    at = prompts.splits(rows, extrap="max", descriptive=[0], dev_frac=0.3, seed=0, units=units, heldout=[3, 6])
    assert (at["dev"] == split["dev"]).all() and (at["train"] == s["train"]).all()
    pipeline.save_harvest(tmp_path, h, [])
    assert pipeline.load_harvest(tmp_path, heldout=[3, 6]).split["heldout_levels"] == [3.0, 6.0]
    assert pipeline.load_harvest(tmp_path).split["heldout_levels"] == [2.0, 5.0]
    assert pipeline.rotated_levels(tmp_path, [6, 3]) == [3.0, 6.0] and pipeline.rotated_levels(tmp_path, None) == [
        2.0, 5.0]  # fmt: skip


def test_harvest_dial_rows_and_behaviour_buckets():
    """Harvest.dial() drops the descriptive-level rows (what exp11's geometry reads); Harvest.by gives no buckets when
    no row has the covariate (behaviour_by "framing" on non-forced budget rows) and raises when only some rows do."""
    rows = [prompts.Row(f"r{i}", f"i{i}", "t", "decision", float(i % 4), [1], cov={"framing": float(i % 3)})
            for i in range(12)]  # fmt: skip
    split = prompts.splits(rows, descriptive=[0], dev_frac=0.3, seed=0)
    h = pipeline.Harvest(rows, [], [0], {0: np.arange(24.0).reshape(12, 2)}, {0: np.zeros((1, 2))},
                         {"p": np.arange(12.0)}, split)  # fmt: skip
    dial = h.dial()
    assert len(dial.rows) == 9 and 0.0 not in dial.levels and dial.acts[0].shape == (9, 2)
    assert dial.values["p"].tolist() == [i for i in range(12) if i % 4] and not dial.split["descriptive"].any()
    by = h.by("framing")
    assert dial.split["train_levels"] == split["train_levels"] and by is not None
    assert by.tolist() == [i % 3 for i in range(12)]
    assert h.by("nothing") is None and h.by(None) is None
    some = pipeline.Harvest([replace(r, cov={}) if i else r for i, r in enumerate(rows)], [], [0], h.acts, h.ref,
                            h.values, split)  # fmt: skip
    with pytest.raises(ValueError, match="lack it"):
        some.by("framing")


def _res(errors: dict[tuple[str, float], list[float]], kl: dict[tuple[str, float], float]) -> dict:
    """A one-target steer_eval result: conditions (arm, lam) with per-row errors and a neutral KL."""
    conds = list(errors)
    return {
        "arm": np.array([a for a, _ in conds]),
        "lam": np.array([lam for _, lam in conds]),
        "target": np.full(len(conds), 4.0),
        "error": np.array([errors[c] for c in conds]),
        "value": np.array([errors[c] for c in conds]),
        "kl_task": np.zeros((len(conds), 2)),
        "kl_neutral": np.array([[kl[c], kl[c]] for c in conds]),
        "template": np.array(["a", "b"]),
        "row": np.array(["r0", "r1"]),
        "level": np.array([0.0, 2.0]),
        "value0": np.array([1.0, 1.0]),
    }


def test_errors_are_read_at_matched_kl_by_interpolation():
    res = _res(
        {
            ("unsteered", 0.0): [1.0, 1.0],
            ("affine", 0.5): [0.6, 0.4],
            ("affine", 1.0): [0.2, 0.0],
            ("prompting", np.nan): [0.3, 0.3],
        },
        {("unsteered", 0.0): 0.0, ("affine", 0.5): 0.1, ("affine", 1.0): 0.3, ("prompting", np.nan): 0.05},
    )
    m = analysis.at_budget(res, "affine", 0.2)
    assert m["error"] == pytest.approx([0.4, 0.2]) and m["lam"][4.0] == pytest.approx(0.75) and m["reached"]
    assert analysis.at_budget(res, "affine", 0.1)["error"] == pytest.approx([0.6, 0.4])  # exactly the first lambda
    below = analysis.at_budget(res, "affine", 0.05)  # below the first lambda's KL: never read toward unsteered
    assert np.isnan(below["error"]).all() and below["unreached"] == [4.0] and below["status"][4.0] == "unreached"
    far = analysis.at_budget(res, "affine", 1.0)
    assert far["error"] == pytest.approx([0.2, 0.0]) and not far["reached"] and far["status"][4.0] == "capped"
    assert analysis.at_budget(res, "prompting", 0.01)["reached"] is False
    assert analysis.at_budget(res, "unsteered", 0.2)["error"] == pytest.approx([1.0, 1.0])
    assert analysis.at_budget(res, "curve", 0.2) == {}


def test_paired_decisions():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(20), 10)
    same = analysis.compare(rng.normal(0.3, 0.02, 200), rng.normal(0.3, 0.02, 200), clusters, 0.1, n_boot=500, seed=0)
    assert same["verdict"] == "line enough" and same["p_equiv"] < 0.05
    better = analysis.compare(
        np.full(200, 0.5), np.full(200, 0.1) + rng.normal(0, 0.01, 200), clusters, 0.1, n_boot=500, seed=0
    )
    assert better["verdict"] == "curve better" and better["p_superior"] < 0.025
    res = _res(
        {("unsteered", 0.0): [1.0, 1.0], ("affine", 1.0): [0.5, 0.5], ("curve", 1.0): [0.5, 0.5],
         ("oracle", 1.0): [0.5, 0.5]},
        {("unsteered", 0.0): 0.0, ("affine", 1.0): 0.2, ("curve", 1.0): 0.2, ("oracle", 1.0): 0.2},
    )  # fmt: skip
    table = {"levels": [0.0, 4.0], "mean": [1.0, 0.0], "sd": [0, 0], "n": [1, 1]}
    a = analysis.analyse_arms(
        res, budgets={"kl_0.2": 0.2}, sesoi=0.1, table=table, n_boot=200, axis="neutral"
    )  # fmt: skip
    assert a["by_budget"]["kl_0.2"]["comparisons"]["affine_vs_curve"]["verdict"] == "line enough"
    assert a["by_budget"]["kl_0.2"]["arms"]["affine"]["moved_wrong_way"]["k"] == 0
    assert "holm" not in a  # no Holm over one comparison in a run; exp14 corrects across runs


def test_wrong_way_share_is_circular_for_months():
    table = analysis.behaviour(np.zeros(12), np.arange(12.0), None, "level")
    assert analysis.target_values(table, np.array([3.0, 11.0])) == pytest.approx([3.0, 11.0])
    res = {"target": np.array([11.0]), "value0": np.array([1.0, 1.0])}
    m = {"target": np.array([11.0, 11.0]), "value": np.array([0.5, 2.0])}  # 1 -> 0.5 wraps toward 11; 1 -> 2 does not
    assert analysis.worse_share(res, m, table, period=12)["k"] == 1
    with pytest.raises(ValueError):
        analysis.behaviour(np.zeros(2), np.zeros(2), None, "nope")


def _ring(n_per: int = 40, d: int = 16, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A curved code: level l on a circle in two dimensions, plus isotropic noise."""
    rng = np.random.default_rng(seed)
    q = np.repeat(np.arange(9.0), n_per)
    X = rng.normal(0, 1, (len(q), d))
    X[:, 0] += 4 * np.cos(q * 2 * np.pi / 10)
    X[:, 1] += 4 * np.sin(q * 2 * np.pi / 10)
    return X, q


@pytest.mark.parametrize("spacing", ["even", "log"])
def test_planted_line_in_curved_activations_is_called_a_line(spacing):
    X, q = _ring()
    items = np.arange(len(q))
    assert geometry.analyse(X, q, items, n_null=60, n_boot=20, seed=0)["verdict"] == "curved"
    P = analysis.planted_line(X, q, spacing=spacing, seed=1)
    assert geometry.analyse(P, q, items, n_null=60, n_boot=20, seed=0)["verdict"] == "line"
    with pytest.raises(ValueError, match="spacing"):
        analysis.planted_line(X, q, spacing="ring", seed=0)


def test_layer_rule_takes_the_earliest_layer_near_the_best_score():
    rule = analysis.layer_rule({3: 0.5, 5: 0.9, 7: 0.95}, {3: 0.9, 5: 0.6, 7: 0.6}, frac=0.9)
    assert rule["layer"] == 5 and rule["how"] == "rule"  # scores 0.45, 0.54, 0.57: 5 is within 90% of 7
    flat = analysis.layer_rule({3: 0.5, 5: 0.9}, {3: -0.1, 5: float("nan")})
    assert flat["layer"] == 5 and flat["how"].startswith("no positive")
    assert analysis.candidates({0: 0.1, 1: 0.5, 2: float("nan"), 3: 0.4}, 2) == [1, 3]
    assert pipeline.layer_list({"n": 2}, 64) == [21, 42] and pipeline.layer_list("all", 3) == [0, 1, 2]
    with pytest.raises(ValueError):
        pipeline.layer_list([5], 4)


def test_organisation_runs_on_cells_with_enough_items():
    rng = np.random.default_rng(0)
    N = np.repeat([3.0, 4.0, 5.0, 6.0], 24)
    k = np.tile(np.repeat([1.0, 2.0, 3.0], 8), 4)
    X = rng.normal(0, 1, (len(N), 8)) + np.outer(N - k, np.eye(8)[0])
    out = analysis.organisation(X, {"N": N, "k": k}, np.arange(len(N)), {"additive": ["N", "k"]}, 0, 30)
    assert out["additive"]["n_cells"] == 12 and 0 <= out["additive"]["p"] <= 1
    few = analysis.organisation(X[:10], {"N": N[:10], "k": k[:10]}, np.arange(10), {"coordinate": ["k", "N"]}, 0, 30)
    assert "skipped" in few["coordinate"]


def test_prompting_words_move_to_neutral_prompts():
    item = _budget_items(1)[0]
    arm = budget.prompt_arm(item, 3)
    pre, suf = prompts.insertion(item, arm)
    assert pre == "" and suf == "\n\n" + budget.arm_note(3)
    n = neutral.build()[0]
    moved = prompts.with_insertion(n, pre, suf)
    assert moved.msgs[0]["content"] == n.msgs[0]["content"] + suf
    raw = prompts.neutral_items(GEMMA2, 10)
    assert len(raw) == 10 and raw[0].text and len({it.template for it in raw}) == 10
    assert prompts.with_insertion(raw[0], "Hint. ", "").text == "Hint. " + raw[0].text


def test_zero_edits_change_nothing_through_the_steering_pass():
    """Every arm at lambda 0 leaves readouts unchanged and KL at 0: the arms share one hook; a per-level extra arm
    (oracle_shift's form: {row level: edit, "other": edit}) and a Scope (several layers, earlier tokens) run too."""
    model, tok = tiny.model("llama"), tiny.tokenizer("qwen")
    items = _budget_items(4)
    rows = prompts.make_rows(tok, QWEN, items, read="decision")
    ros = [readouts.for_item(tok, QWEN, it, "p_call") for it in items]
    nrows = prompts.neutral_rows(tok, QWEN, prompts.neutral_items(QWEN, 4), positions=1)
    acts = passes.harvest(model, tok, rows, [1], {})[0][1]
    fit = analysis.fit_arms(acts, np.array([r.level for r in rows]), None, k_pca=2)
    table = readouts.behaviour_table(np.ones(len(rows)), np.array([r.level for r in rows]))
    res = passes.steer_eval(
        model,
        tok,
        layer=1,
        fit=fit,
        rows=rows,
        ros=ros,
        neutral=nrows,
        targets=[1.0],
        arms=["random", "affine", "curve", "chord", "snap", "oracle", "oracle_shift", "affine@scope"],
        lams=[0.0],
        table=table,
        extra={
            "oracle": lambda t, lam: steer.span_fn(fit.pca, acts.mean(0), lam),
            "oracle_shift": lambda t, lam: {
                **{q: steer.add_fn(acts.mean(0), lam) for q in (0.0, 1.0, 2.0, 3.0, 4.0)},
                "other": steer.add_fn(acts.mean(0), lam),
            },
            "affine@scope": lambda t, lam: passes.Scope(
                ((0, steer.arm_fn(fit, "affine", t, lam)), (1, steer.arm_fn(fit, "affine", t, lam))), back=1
            ),
        },
        random_dirs=2,
        bs=3,
    )
    # lambda 0 is an edit (h + 0 x ...), not None: the cached path runs it beside its clean member, equal up to the
    # rounding of the member's batch position (KL measured <= 5.6e-16), so "0" means <= 1e-12, not bit-zero
    assert len(res["arm"]) == 11 and np.allclose(res["value"], res["value0"][None]) and (res["kl_task"] <= 1e-12).all()
    assert {"random_0", "random_1", "oracle", "oracle_shift", "chord", "snap_lo", "snap_hi", "affine@scope"} <= set(
        res["arm"].tolist()
    )
    assert (res["kl_neutral"] <= 1e-12).all()
    one = passes.steer_eval(
        model,
        tok,
        layer=1,
        fit=fit,
        rows=rows,
        ros=ros,
        neutral=nrows,
        targets=[1.0],
        arms=["affine@scope"],
        lams=[1.0],
        table=table,
        extra={"affine@scope": lambda t, lam: passes.Scope(((0, steer.replace_fn(acts.mean(0) * 3, lam)),), back=1)},
        bs=3,
    )
    assert (one["kl_task"][1] > 0).all() and (one["kl_neutral"][1] > 0).all()


def test_cross_fitted_arms_edit_each_row_with_its_folds_fit():
    """With one fit per fold and a fold per row, each row reads exactly what its fold's fit alone gives it (lambda
    arms and an extra arm crossed per fold), the neutral rows read fold 0's; the random arm calibrates on the crossed
    edits; the patch test and the sampled completions take per-fold / per-row edits."""
    model, tok = tiny.model("llama"), tiny.tokenizer("qwen")
    items = _budget_items(6)
    rows = prompts.make_rows(tok, QWEN, items, read="decision")
    ros = [readouts.for_item(tok, QWEN, it, "p_call") for it in items]
    nrows = prompts.neutral_rows(tok, QWEN, prompts.neutral_items(QWEN, 4), positions=1)
    acts = passes.harvest(model, tok, rows, [1], {})[0][1]
    lv = np.array([r.level for r in rows])
    rng = np.random.default_rng(0)
    fits = [analysis.fit_arms(acts + s * rng.standard_normal(acts.shape), lv, None, k_pca=2) for s in (0.0, 0.3)]
    assert not np.allclose(fits[0].direction, fits[1].direction)
    fold = np.arange(len(rows)) % 2
    table = readouts.behaviour_table(np.ones(len(rows)), lv)

    def extra(f: steer.Fit) -> dict:
        return {"oracle": lambda t, lam: steer.span_fn(f.pca, acts.mean(0), lam)}

    kw = {"layer": 1, "rows": rows, "ros": ros, "neutral": nrows, "targets": [1.0], "lams": [0.5, 1.0],
          "table": table, "bs": 3, "arms": ["affine", "curve", "oracle"]}  # fmt: skip
    both = passes.steer_eval(model, tok, fit=fits, fold=fold, **kw,
                             extra=pipeline.crossed_arms([extra(f) for f in fits], fold, prompts.levels_of(rows)))  # fmt: skip
    ones = [passes.steer_eval(model, tok, fit=f, extra=extra(f), **kw) for f in fits]
    for k, one in enumerate(ones):
        assert list(one["arm"]) == list(both["arm"])
        np.testing.assert_allclose(both["value"][:, fold == k], one["value"][:, fold == k], rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(both["kl_neutral"], ones[0]["kl_neutral"], rtol=1e-4, atol=1e-7)
    assert not np.allclose(ones[0]["value"][1:], ones[1]["value"][1:], rtol=1e-3)  # the two fits do differ
    with pytest.raises(ValueError, match="fold per row"):
        passes.steer_eval(model, tok, fit=fits, **kw)
    rand = passes.steer_eval(model, tok, fit=fits, fold=fold, **{**kw, "arms": ["random"]}, random_dirs=1,
                             random_lams=[2.0], budgets=[0.01], calib_rows=4)  # fmt: skip
    assert "random_0" in rand["arm"].tolist()
    pkw = {"layer": 1, "rows": rows, "ros": ros, "targets": [1.0], "target_acts": {1.0: acts.mean(0)}, "table": table,
           "floor": 0.0, "n_random": 1, "n_boot": 50, "bs": 3}  # fmt: skip
    same = passes.patching(model, tok, fit=[fits[0], fits[0]], fold=fold, **pkw)
    assert same["sufficiency"]["offline"] == passes.patching(model, tok, fit=fits[0], **pkw)["sufficiency"]["offline"]
    crossed = passes.patching(model, tok, fit=fits, fold=fold, nec_rows=rows, nec_ros=ros, nec_fold=fold, **pkw)
    assert crossed["dim"] == 1 and crossed["necessity"]["n_rows_per_fold"] == [3, 3]
    # each necessity row is edited by its own fold's fit (off-line basis, mean and random directions)
    offs = [steer.offline_basis(f) for f in fits]
    dirs = {"inside": [[], []], "outside": [[steer.random_direction(f, 1, "outside")] for f in fits]}  # tiny d
    nec = (rows, ros, table, None, None, 3)
    both = passes._necessity(model, tok, 1, offs, [f.mean for f in fits], dirs, *nec, fold)
    for k in (0, 1):
        one = passes._necessity(model, tok, 1, [offs[k]], [fits[k].mean], {w: [d[k]] for w, d in dirs.items()}, *nec,
                                np.zeros(len(rows), int))  # fmt: skip
        for key, v in one.items():
            np.testing.assert_allclose(both[key][fold == k], v[fold == k], rtol=1e-4, atol=1e-6)
        if k == 0:  # fold 0's fit everywhere (one shared fit) edits fold 1's rows differently
            assert not np.allclose(both["offline"][fold == 1], one["offline"][fold == 1], rtol=1e-3, atol=1e-6)
    f0 = steer.arm_fn(fits[0], "affine", 1.0, 1.0)
    gen = {"layer": 1, "n": 2, "max_new_tokens": 2, "seed": 0, "bs": 4}
    assert passes.sample_completions(model, tok, rows, fn=[f0] * len(rows), **gen) == passes.sample_completions(
        model, tok, rows, fn=f0, **gen
    )


def test_params_merge_smoke_and_resolve_runs(tmp_path):
    spec = JobSpec(
        id="x",
        exp="exp10_harvest",
        model="qwen3.8-27b",
        question="q",
        why_it_matters="w",
        params={"task_params": {"a": 1, "b": 2}, "smoke_params": {"task_params": {"b": 3}}},
    )
    assert pipeline.params_of(spec, {"task_params": {}, "n": 5}, {"n": 1})["n"] == 5
    smoke = pipeline.params_of(spec.model_copy(update={"smoke": True}), {"task_params": {}, "n": 5}, {"n": 1})
    assert smoke["n"] == 1 and smoke["task_params"] == {"a": 1, "b": 3}
    for stamp, status in (("20260101-000000", "ok"), ("20260102-000000", "ok"), ("20260103-000000", "error")):
        io.write_json(tmp_path / f"{stamp}_job" / "done.json", {"status": status})
    assert pipeline.resolve_run(tmp_path / "*_job").name == "20260102-000000_job"
    assert smoke["smoke"] is True and "smoke" not in pipeline.params_of(spec, {"task_params": {}}, {})
    with pytest.raises(FileNotFoundError):
        pipeline.resolve_run(tmp_path / "*_other")
    assert report.fmt(analysis.rate_ci(3, 10)).endswith("(3/10)") and report.fmt(None) == "n/a"


def _arms_res(gains: dict[str, float], kls: dict[float, float], n: int = 300, seed: int = 0) -> dict:
    """A three-target steer_eval result: 8 uneven templates, per-arm error reductions per unit lambda."""
    rng = np.random.default_rng(seed)
    e0 = rng.uniform(0.2, 0.6, n)
    conds = []  # (arm, lam, target, error, neutral KL)
    for h in (1.0, 4.0, 7.0):
        conds.append(("unsteered", 0.0, h, e0, 0.0))
        conds += [(arm, lam, h, np.clip(e0 - gain * e0 * lam / min(kls), 0, None), kl)
                  for arm, gain in gains.items() for lam, kl in kls.items()]  # fmt: skip
    arm, lam, target, err, kl = zip(*conds, strict=True)
    return {"arm": np.array(arm), "lam": np.array(lam), "target": np.array(target), "error": np.array(err),
            "value": np.array(err), "kl_task": np.zeros((len(conds), n)), "kl_neutral": np.outer(kl, np.ones(100)),
            "template": np.array([f"t{i % 8}" for i in range(n)]), "value0": e0, "row": np.arange(n),
            "level": np.zeros(n)}  # fmt: skip


TABLE = {"levels": [0, 8], "mean": [0, 0], "sd": [0, 0], "n": [1, 1]}


def test_a_budget_below_the_lambda_grid_gets_no_verdict():
    """The curve removes 9x more error per lambda, but the first lambda's KL (1.5 nats) is far above the anchored
    budget (0.03): interpolating both arms toward the unsteered point would call that 'line enough'."""
    res = _arms_res({"affine": 0.05, "curve": 0.45}, {0.05: 1.5, 0.1: 3.0, 0.2: 6.0})
    a = analysis.analyse_arms(res, budgets={"anchor": 0.03}, sesoi=0.10, table=TABLE, n_boot=500, axis="neutral")
    entry = a["by_budget"]["anchor"]
    c = entry["comparisons"]["affine_vs_curve"]
    assert c["verdict"] == "unreached" and c["unreached_targets"] == [1.0, 4.0, 7.0] and "estimate" not in c
    assert entry["arms"]["affine"]["error"]["mean"] is None and entry["arms"]["affine"]["lam"] == {
        1.0: None,
        4.0: None,
        7.0: None,
    }
    assert entry["comparisons"]["unsteered_vs_affine"]["verdict"] == "unreached"
    reached = analysis.analyse_arms(res, budgets={"kl_1.5": 1.5}, sesoi=0.10, table=TABLE, n_boot=500, axis="neutral")
    assert reached["by_budget"]["kl_1.5"]["comparisons"]["affine_vs_curve"]["verdict"] == "curve better"


def test_line_enough_needs_the_steerability_gate():
    """Inside the grid, but neither arm moves the error by more than the SESOI: equivalence would be vacuous. (TABLE
    gives every target the same behaviour, so contrast efficacy is undefined and the gate falls back to the error
    drop; the efficacy form is tested in test_steerability_gate_tracks_targets_level_by_level.)"""
    grid = {0.005: 0.01, 0.01: 0.02, 0.02: 0.04}
    weak = _arms_res({"affine": 0.01, "curve": 0.012, "oracle": 0.012}, grid)
    a = analysis.analyse_arms(weak, budgets={"b": 0.03}, sesoi=0.10, table=TABLE, n_boot=500, axis="neutral")
    c = a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]
    assert c["verdict"] == "edit too local" and not c["steerability"]["steerable"]  # even the oracle cannot move it
    assert c["raw_verdict"] == "line enough" and stats_tost_inside(c)
    strong = _arms_res({"affine": 0.5, "curve": 0.5, "oracle": 0.5}, grid)
    b = analysis.analyse_arms(strong, budgets={"b": 0.03}, sesoi=0.10, table=TABLE, n_boot=500, axis="neutral")
    c2 = b["by_budget"]["b"]["comparisons"]["affine_vs_curve"]
    assert c2["steerability"]["steerable"] and c2["steerability"]["lo"] > 0.1
    assert c2["verdict"] == "line enough" and c2["kl"] == "matched"
    assert c2["n_clusters"] == 8 and c2["ci90_t"] is not None  # 8 templates: the small-G t interval is computed
    assert set(b["by_budget"]["b"]["per_level"]) == {"1", "4", "7"}  # a verdict per held-out level too
    both_miss = _arms_res({"affine": 0.2, "curve": 0.2, "oracle": 0.9}, grid)  # equal, but far from the oracle
    m = analysis.analyse_arms(both_miss, budgets={"b": 0.03}, sesoi=0.10, table=TABLE, n_boot=500, axis="neutral")
    assert m["by_budget"]["b"]["comparisons"]["affine_vs_curve"]["verdict"] == "both miss the target"


def stats_tost_inside(c: dict) -> bool:
    return -c["sesoi"] < c["ci90"][0] and c["ci90"][1] < c["sesoi"]


def _contrast_res(mode: str) -> tuple[dict, dict]:
    """Line arm on rows at their own level steered to every training target; readouts either pulled toward one
    value whatever the target ("pull", the replacement form's shared pull) or toward the target's behaviour."""
    rng = np.random.default_rng(0)
    n, targets = 60, (0.0, 2.0, 4.0)
    table = readouts.behaviour_table(np.repeat([0.1, 0.3, 0.5], 4), np.repeat(targets, 4))
    v0 = rng.uniform(0.6, 0.9, n)  # unsteered far from every target, so any pull lowers the error
    conds: dict[tuple[str, float, float], np.ndarray] = {}
    for h in targets:
        conds[("unsteered", 0.0, h)] = v0
        for lam in (0.1, 1.0):
            goal = 0.3 if mode == "pull" else 0.1 + 0.1 * h
            conds[("affine", lam, h)] = (1 - lam) * v0 + lam * goal
    keys = list(conds)
    value = np.array([conds[k] for k in keys])
    err = np.abs(value - np.array([0.1 + 0.1 * h for _, _, h in keys])[:, None])
    res = {"arm": np.array([k[0] for k in keys]), "lam": np.array([k[1] for k in keys]),
           "target": np.array([k[2] for k in keys]), "value": value, "error": err,
           "kl_task": np.zeros_like(value), "kl_neutral": np.array([[{0.0: 0.0, 0.1: 0.01, 1.0: 0.1}[k[1]]] * 4 for k in keys]),
           "template": np.array([f"t{i % 6}" for i in range(n)]), "row": np.arange(n), "level": np.zeros(n),
           "value0": v0}  # fmt: skip
    return res, table


def test_layer_rule_efficacy_ignores_the_pull_every_target_shares():
    pull, table = _contrast_res("pull")
    line, zero = analysis.at_budget(pull, "affine", 0.1), analysis.at_budget(pull, "unsteered", 0.0)
    assert np.mean(line["error"]) < 0.5 * np.mean(zero["error"])  # 1 - e_line / e_0 would call this efficacy
    eff = analysis.contrast_efficacy(pull, "affine", 0.1, table)
    assert eff["efficacy"] == pytest.approx(0.0, abs=1e-9) and eff["lam"] == pytest.approx(1.0)
    track, _ = _contrast_res("track")
    assert analysis.contrast_efficacy(track, "affine", 0.1, table)["efficacy"] == pytest.approx(1.0)
    mid = analysis.contrast_efficacy(track, "affine", 0.055, table)  # halfway between the lambdas' KL
    assert mid["lam"] == pytest.approx(0.55) and 0 < mid["efficacy"] < 1
    below = analysis.contrast_efficacy(track, "affine", 0.001, table)
    assert below["status"] == "unreached" and np.isnan(below["efficacy"])


def _qwen_like_tokenizer():
    """Qwen's pre-tokenizer regex glues punctuation to a following newline (",\n")."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    qwen_re = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(qwen_re), "isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tk.decoder = decoders.ByteLevel()
    corpus = [linepos.wrap(PROSE, w)[0] for w in range(20, 60)] * 20
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=600, special_tokens=["<pad>"],
                           initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))  # fmt: skip
    return PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>")


PROSE = (
    "It was a bright cold day in April, and the clocks were striking thirteen. Winston Smith, his chin nuzzled "
    "into his breast in an effort to escape the vile wind, slipped quickly through the glass doors of Victory "
    "Mansions, though not quickly enough to prevent a swirl of gritty dust from entering along with him."
)


def test_linepos_rows_never_end_on_a_token_that_holds_the_newline():
    tok, spec = _qwen_like_tokenizer(), MODELS["qwen3-8b-base"]
    items = linepos.chunk_items(PROSE, [30, 40], "t:0")
    dropped: dict[str, int] = {}
    rows = prompts.make_rows(tok, spec, items, level_key="r", dropped=dropped)
    assert rows and not [r for r in rows if "\n" in tok.decode(r.ids[-1:])]
    assert not dropped  # linepos reads only letter/digit word ends: no read token runs past its character
    for r in rows:  # every kept read ends exactly at the word's last character
        it = next(i for i in items if i.id == r.item)
        assert tok.decode(r.ids) == (it.text or "")[: it.markers[r.read] + 1]
    glued = Item(id="g", task="linepos", template="t", text="the end,\nnext word", read=["p0"], markers={"p0": 7},
                 levels={"w": 8}, level_key="r", gold={"pos_levels": {"r": [0.0]}})  # fmt: skip
    rows = prompts.make_rows(tok, spec, [glued], level_key="r", dropped=dropped)
    assert not rows and dropped == {"g": 1}  # a misaligned marker read (",\n" is one token) is still dropped
    h = pipeline.Harvest(rows, [], [], {}, {}, {}, {}, dropped)
    assert h.dropped_reads()["total"] == 1 and h.dropped_reads()["items"] == 1


def test_linepos_unread_share_does_not_depend_on_r():
    """The share of word ends that are not read is flat in r (a token-alignment check that drops punctuation-final
    words before a newline only gives ~30% at r <= 1, 0 at r >= 15)."""
    tok, spec = _qwen_like_tokenizer(), MODELS["qwen3-8b-base"]
    text = " ".join(linepos.paragraphs(linepos.strip_gutenberg((FIX / "prose_mini.txt").read_text())))
    widths = list(range(20, 95, 5))
    items = linepos.chunk_items(text, widths, "t:0")
    dropped: dict[str, int] = {}
    rows = prompts.make_rows(tok, spec, items, level_key="r", dropped=dropped)
    assert rows and not dropped
    read = Counter(int(r.level) for r in rows)
    ends = Counter()  # every word end but the last, by r (as linepos.wrap computes it)
    words = text.split()
    for w in widths:
        line_len = len(words[0])
        for nxt in words[1:]:
            ends[w - line_len] += 1
            line_len = line_len + 1 + len(nxt) if line_len + 1 + len(nxt) <= w else len(nxt)
    low, high = [range(0, 4), range(10, 95)]
    share = [1 - sum(read[r] for r in rs) / sum(ends[r] for r in rs) for rs in (low, high)]
    assert 0 < share[0] < 0.2 and abs(share[0] - share[1]) < 0.05


def test_dev_r2_reads_the_level_value_not_its_index():
    rng = np.random.default_rng(0)
    lv = np.repeat([0.0, 1.0, 2.0, 10.0], 40)
    X = np.outer(lv, np.eye(6)[0]) + rng.normal(0, 0.3, (len(lv), 6))
    items, mask = np.arange(len(lv)), np.ones(len(lv), bool)
    assert analysis.dev_r2(X, lv, items, mask) > 0.95
    assert geometry.probe_scores(X, lv, items)[1] < 0.9  # the index 0..3 is not linear in a code linear in the value


def test_bootstrap_units_come_from_item_fields():
    items = _budget_items(4)
    rows = prompts.make_rows(tiny.tokenizer("qwen"), QWEN, items, read="decision")
    p = {**pipeline.DEFAULTS, "cluster": "meta.base", "strata": "template"}
    ctx = pipeline.Ctx(None, None, QWEN, {it.id: it for it in items}, p, 0)
    u = pipeline.units(ctx, rows)
    assert u["cluster"].tolist() == [it.meta["base"] for it in items]
    assert u["stratum"].tolist() == [it.template for it in items]
    with pytest.raises(ValueError, match="missing"):
        pipeline.units(pipeline.Ctx(None, None, QWEN, ctx.items, {**p, "cluster": "meta.nope"}, 0), rows)


def _harvest_items(p: dict, readout: str | None = None) -> list[Item]:
    """The items a budget harvest spec's params build (Gate B's cue taken as stated; `readout`: its by_readout rows)."""
    tp, where = p["task_params"], p["where"]
    if readout is not None:
        rows = p["by_readout"][readout]
        tp, where = {**tp, "cues": ["stated"], **rows.get("task_params", {})}, {"meta.cue": "stated", **rows["where"]}
    lo, hi = p["level_range"]
    items = pipeline.task_items(p["task"], tp, where, 0, twin_levels=p["twin_levels"])
    return [it for it in items if lo <= it.levels["r"] <= hi]


@pytest.mark.parametrize("name", ["budget_qwen38_pilot", "budget_gemma4_31b_it_pilot"])
def test_budget_harvest_spec_has_two_twin_families_with_the_row_counts_it_states(name):
    """Every base transcript of the committed harvest spec (and its smoke version) is at every r inside level_range.
    N-family bases (even reps) rewrite only the budget, so k is constant and N = k + r moves with r; k-family bases
    (odd reps) keep N and cut the transcript after k = N - r calls. Each family's k mix (N-family) or N mix (k-family)
    is identical at every r. Rows per family and level, and in all, are the spec's n (p_forced: three framings;
    p_check rows have no k-cut twins)."""
    spec = load_spec(ROOT / f"jobs/exp10_harvest/{name}.yaml")
    for smoke in (False, True):
        p = pipeline.params_of(spec.model_copy(update={"smoke": smoke}), pipeline.DEFAULTS, pipeline.SMOKE)
        lo, hi = p["level_range"]
        levels = list(map(float, range(int(lo), int(hi) + 1)))
        mix: dict[tuple[str, float], Counter] = {}
        per_base: dict[str, list] = {}
        items = _harvest_items(p)
        for it in items:
            fam = it.meta["twin_family"]
            assert it.meta["twinned"] and not it.meta["eval_only"] and it.levels["N"] == it.levels["k"] + it.levels["r"]
            assert (fam == "k") == it.id.endswith(f"-cut{int(it.levels['r'])}") and fam in ("N", "k")
            mix.setdefault((fam, it.levels["r"]), Counter())[it.levels["k" if fam == "N" else "N"]] += 1
            per_base.setdefault(it.meta["base"], []).append(it)
        for its in per_base.values():
            fam = its[0].meta["twin_family"]
            assert {it.meta["twin_family"] for it in its} == {fam} and sorted(it.levels["r"] for it in its) == levels
            fixed = "k" if fam == "N" else "N"  # N-family: calls made fixed; k-family: the stated budget fixed
            assert len({it.levels[fixed] for it in its}) == 1 and len({it.levels["S"] for it in its}) == 1
            assert all(it.levels["S"] > it.levels["k"] + max(levels) for it in its)  # every budget rewrite binds
        for fam in ("N", "k"):
            assert len({tuple(sorted(mix[fam, x].items())) for x in levels}) == 1  # identical mix at every r
        rows = Counter((it.meta["twin_family"], it.levels["r"]) for it in items)
        bases = Counter(its[0].meta["twin_family"] for its in per_base.values())
        assert bases["N"] == bases["k"] and set(rows.values()) == {bases["N"]}  # one row per base and level
        assert p["split"]["dev_by"] == "meta.base"
        if not smoke:
            assert bases["N"] == 100 and len(items) == spec.n["rows"] == 1800
            assert all(rows["N", x] + rows["k", x] == spec.n["items_per_level"] == 200 for x in levels)
            forced = _harvest_items(p, "p_forced")
            assert len(forced) == 5400 and Counter(it.meta["twin_family"] for it in forced) == {"N": 2700, "k": 2700}
            its = _harvest_items(p, "p_check")  # the optional check cannot be cut: N-family only
            assert len(its) == 1800 and {it.meta["twin_family"] for it in its} == {"N"}
            its = _harvest_items(p, "p_check_compete")  # the competing check: a retry k-family on the odd reps
            assert len(its) == 1800 and Counter(it.meta["twin_family"] for it in its) == {"N": 900, "k": 900}
        else:
            assert bases["N"] == 4 and len(per_base) == 8  # smoke: per N 6, 7 reps 0, 2 N-family and 1, 3 k-cut


@pytest.mark.parametrize("name", ["budget_qwen38_pilot", "budget_gemma4_31b_it_pilot"])
@pytest.mark.parametrize("readout", ["p_scan", "p_verify", "p_verify_compete"])
def test_budget_harvest_routes_the_gate_b_design_rows_with_both_twin_families(name, readout):
    """Gate B amended 2026-12-12: whichever design wins (its share readout p_scan, p_verify or p_verify_compete),
    params.readout_from routes the harvest to that design's rows (by_readout), under Gate B's cue, at every r of
    level_range: half the bases N-family (only the budget rewritten, k fixed), half a retry k-family (N fixed, calls
    made grown by retries); r = N - k on every row; every row names the two tools its share reads."""
    spec = load_spec(ROOT / f"jobs/exp10_harvest/{name}.yaml")
    kind = {"p_scan": "scan_submit", "p_verify": "fixed_check", "p_verify_compete": "check_compete"}[readout]
    for smoke in (False, True):
        p = pipeline.params_of(spec.model_copy(update={"smoke": smoke}), pipeline.DEFAULTS, pipeline.SMOKE)
        items = _harvest_items(p, readout)
        lo, hi = p["level_range"]
        levels = list(map(float, range(int(lo), int(hi) + 1)))
        per_base: dict[str, list] = {}
        for it in items:
            assert it.meta["readout"] == kind and it.meta["twinned"] and not it.meta["eval_only"]
            assert it.levels["r"] == it.levels["N"] - it.levels["k"]
            per_base.setdefault(it.meta["base"], []).append(it)
        fams = Counter(its[0].meta["twin_family"] for its in per_base.values())
        assert fams["N"] == fams["k"] > 0
        for its in per_base.values():
            fixed = "k" if its[0].meta["twin_family"] == "N" else "N"
            assert sorted(it.levels["r"] for it in its) == levels and len({it.levels[fixed] for it in its}) == 1
        if not smoke:
            assert len(items) == 1800 and fams["N"] == 100
    want = ["scan", "submit"] if readout == "p_scan" else ["verify", "lookup"]  # tool_choice's names (test_readouts)
    assert all(
        it.gold["choice"] == want and [t["function"]["name"] for t in it.tools or []][-1] in want for it in items
    )
    gb = pipeline.GATE_B_READOUT.get(readout, readout)
    assert gb == readout.replace("_compete", "")  # p_verify_compete reads as p_verify on harvest rows


def test_per_level_caps_each_level_or_spreads_a_total():
    lv = np.repeat([0.0, 1.0, 2.0], [5, 3, 8])
    idx = prompts.per_level(lv, 2, seed=0)
    assert Counter(lv[idx].tolist()) == {0.0: 2, 1.0: 2, 2.0: 2} and (np.diff(idx) > 0).all()
    assert (prompts.per_level(lv, 4, seed=0, total=True) == prompts.per_level(lv, 2, seed=0)).all()  # ceil(4 / 3)
    assert len(prompts.per_level(lv, None, seed=0)) == len(prompts.per_level(lv, 99, seed=0, total=True)) == 16
    assert (prompts.per_level(lv, 2, seed=0) == prompts.per_level(lv, 2, seed=0)).all()


def test_margin_is_half_the_mean_gap_between_neighbouring_training_levels():
    lv = np.repeat([0.0, 1.0, 2.0, 3.0, 4.0], 4)
    vals = np.repeat([0.1, 0.9, 0.3, 0.5, 0.6], 4)  # level 1 is held out, so its 0.9 never enters
    m = analysis.margin(vals, lv, [0.0, 2.0, 3.0, 4.0], 0.5, "behaviour")
    assert m["gaps"] == pytest.approx([0.2, 0.2, 0.1]) and m["value"] == pytest.approx(0.5 * 0.5 / 3)
    months = analysis.margin(np.zeros(12), np.arange(12.0), [0, 2, 3, 5, 6, 8, 9, 11], 0.5, "level")
    assert months["value"] == pytest.approx(0.5 * 11 / 7)  # target "level": the gaps are the level steps
    spec = JobSpec(id="x", exp="exp13_analyze", model="qwen3.8-27b", question="q", why_it_matters="w",
                   sesoi={"half_gap": 0.5})  # fmt: skip
    assert analysis.sesoi_of(spec, m) == m["value"]
    with pytest.raises(ValueError, match="frozen by the pick"):
        analysis.sesoi_of(spec)


def test_line_enough_needs_the_months_positive_control_only_when_it_gates():
    """The positive control is descriptive by default (gate=False) and gates line enough only with gate=True."""
    grid = {0.005: 0.01, 0.01: 0.02, 0.02: 0.04}
    strong = _arms_res({"affine": 0.5, "curve": 0.5, "oracle": 0.5}, grid)

    def run(control: dict | None, gate: bool = True) -> tuple[dict, dict]:
        a = analysis.analyse_arms(strong, budgets={"b": 0.03}, sesoi=0.10, table=TABLE, n_boot=300, axis="neutral")
        return a, analysis.positive_control(a, control, gate=gate)

    a, pc = run(None, gate=False)
    assert not pc["passed"] and pc["role"].startswith("descriptive")
    assert a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]["verdict"] == "line enough"

    a, pc = run(None)
    assert not pc["passed"]
    assert (
        a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]["verdict"] == "undetermined: positive control not passed"
    )
    assert all(d["affine_vs_curve"]["verdict"] == "undetermined: positive control not passed"
               for d in a["by_budget"]["b"]["per_level"].values())  # fmt: skip
    assert not run({"passed": False, "tasks": {"months": {"verdict": "line enough"}}})[1]["passed"]
    a, pc = run({"passed": True, "tasks": {"months": {"verdict": "curve better", "planted_arc": "curved"}}})
    assert pc["passed"] and a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]["verdict"] == "line enough"


def test_random_arm_is_the_median_direction():
    """The median DIRECTION by mean error (one real edit), not the per-row median over directions."""
    grid = {0.05: 1.0, 0.1: 2.0}
    res = _arms_res({f"random_{k}": g for k, g in enumerate((0.9, 0.0, 0.2, 0.5))} | {"affine": 0.9}, grid)
    rng = np.random.default_rng(3)
    for k in (2, 3):  # scramble two directions' rows: a per-row median would match no direction
        for c in np.flatnonzero(res["arm"] == f"random_{k}"):
            res["error"][c] = rng.permutation(res["error"][c])
    m = analysis.arms_at(res, 1.5)
    each = [analysis.at_budget(res, f"random_{k}", 1.5)["error"] for k in range(4)]
    assert m["random"]["median_direction"] == 3  # by mean error, gains 0.9 < 0.5 < 0.2 < 0.0: lower middle = 0.5
    np.testing.assert_allclose(m["random"]["error"], each[3])
    assert not np.allclose(np.median(np.stack(each), 0), each[3])
    a = analysis.analyse_arms(res, budgets={"b": 1.5}, sesoi=0.02, table=TABLE, n_boot=200, axis="neutral")
    d = a["by_budget"]["b"]["arms"]["random"]["directions"]
    assert d["n"] == 4 and d["chosen"] == 3 and d["min"] < d["median"] < d["max"]
    res_u = _arms_res({"random_0": 0.9, "random_1": 0.0, "random_2": 0.2}, {0.05: 1.0, 0.1: 2.0})
    res_u["kl_neutral"][res_u["arm"] == "random_0"] += 10.0  # random_0 unreached at 1.5: ranks last
    assert analysis.arms_at(res_u, 1.5)["random"]["median_direction"] == 1  # else 2 (gains 0.9, 0.2, 0.0)
    assert a["by_budget"]["b"]["comparisons"]["random_vs_affine"]["verdict"] in ("affine beats random", "undetermined")
    fr = analysis.frontier(res)
    assert "random" in fr and not any(k.startswith("random_") for k in fr) and fr["random"]["directions"] == 4


def test_capability_accuracy_is_read_at_the_budget():
    res = _arms_res({"affine": 0.5}, {0.05: 1.0, 0.1: 2.0})
    acc = np.where(res["lam"][:, None] == 0.1, 0.0, 1.0) * np.ones((len(res["arm"]), 4))  # the bigger lambda: all wrong
    res.update(acc_qa=acc, qa_row=np.array([f"q{i}" for i in range(4)]))
    m = analysis.at_budget(res, "affine", 1.5)  # halfway between the lambdas' KL
    assert m["acc_qa"] == pytest.approx(np.full(12, 0.5))
    a = analysis.analyse_arms(res, budgets={"b": 1.5}, sesoi=0.1, table=TABLE, n_boot=200, axis="neutral")
    assert a["by_budget"]["b"]["arms"]["affine"]["qa_accuracy"]["mean"] == pytest.approx(0.5)
    assert a["by_budget"]["b"]["arms"]["unsteered"]["qa_accuracy"]["mean"] == pytest.approx(1.0)


def test_qa_rows_on_a_tiny_model():
    from curveline.tasks import qa

    assert len(qa.questions()) == 100 and len({q[0] for q in qa.questions()}) == 100
    assert pipeline.DEFAULTS["collateral"]["qa_rows"] <= len(qa.questions())  # the collateral KL's 32 QA rows
    answers = {a for _, _, a in qa.questions()}
    assert all(" " not in a for a in answers)  # one word: the scored first token starts the whole answer
    assert not answers & {"Buenos", "Addis", "Mexico", "Carbon", "Sun", "Atlantic"}  # multi-word, or after "The"
    asked = {q for _, q, _ in qa.questions()}
    assert "Which element has the chemical symbol O?" in asked
    assert "Which day of the week comes just before Sunday?" in asked
    model, tok = tiny.model("llama"), tiny.tokenizer("qwen")
    for spec, t in ((QWEN, tok), (GEMMA2, tiny.tokenizer("gemma2"))):  # chat items; "Question:...Answer:" for base
        ctx = pipeline.Ctx(model, t, spec, {}, dict(pipeline.DEFAULTS), 0)
        rows, gold = pipeline.qa_rows(ctx, 5)
        assert len(rows) == len(gold) == 5 and all(gold)
        assert t.decode(rows[0].ids).rstrip().endswith("Answer:")


def test_dev_test_split_keeps_every_rendering_of_a_problem_on_one_side():
    """With dev_by an Item field (meta.base) the split takes whole problems, stratified by level."""
    rows = [prompts.Row(f"p{b}-r{k}", f"p{b}-r{k}", f"t{k}", "decision", float(b % 6), [1]) for b in range(36)
            for k in range(8)]  # fmt: skip
    units = [r.id.split("-r")[0] for r in rows]  # 8 renderings per problem, 6 problems per level
    s = prompts.splits(rows, dev_frac=0.34, seed=0, units=units)
    side = {}
    for u, d in zip(units, s["dev"], strict=True):
        side.setdefault(u, set()).add(bool(d))
    assert all(len(v) == 1 for v in side.values())  # no problem on both sides
    per_level = Counter(float(u[1:]) % 6 for u, v in side.items() if v == {True})
    assert set(per_level.values()) == {2}  # 2 of 6 problems per level in dev


def test_levels_from_a_measured_value_under_one_fixed_prompt(tmp_path):
    """Confidence / refusal geometry fits natural variation under one prompt, binned by the measured agreement (or
    refusal rate) of each item."""
    items = _budget_items(6)
    run = tmp_path / "gate"
    run.mkdir()
    io.write_json(run / "done.json", {"status": "ok"})
    vals = [0.05, 0.3, 0.5, 0.95, 1.0, None]
    io.write_jsonl(run / "per_item.jsonl", [{"id": it.id, "agreement": v} for it, v in zip(items, vals, strict=True)])
    out = pipeline.measured_levels(items, {"run": str(run), "key": "agreement", "bins": [0, 0.25, 0.5, 0.75, 1.0]})
    assert [it.levels["measured"] for it in out] == [0.0, 1.0, 2.0, 3.0, 3.0]  # the last bin is closed
    assert all(it.level_key == "measured" for it in out) and len(out) == 5  # no measurement: dropped


def test_quantile_bins_merge_thin_bins_and_copy_strata(tmp_path):
    """D: equal-count bins on the measured value (ties collapse), bins under min_rows merged into the smaller
    neighbour; per-item fields (strata for exp11) copied to meta."""
    v = np.r_[np.full(40, 1.0), np.linspace(0, 0.9, 60)]  # a heavy top value, as agreement among committed answers
    edges = pipeline.bin_edges(v, {"quantiles": 7, "min_rows": 15})
    counts = np.histogram(v, bins=edges)[0]
    assert (counts >= 15).all() and len(edges) - 1 < 7 and counts.sum() == 100
    assert np.array_equal(pipeline.bin_edges(v, {"bins": [0, 0.5, 1.0]}), [0, 0.5, 1.0])
    items = _budget_items(6)
    run = tmp_path / "gate"
    run.mkdir()
    io.write_json(run / "done.json", {"status": "ok"})
    io.write_jsonl(run / "per_item.jsonl", [{"id": it.id, "agreement": 0.1 * i, "modal_correct": i % 2 == 0}
                                            for i, it in enumerate(items)])  # fmt: skip
    out = pipeline.measured_levels(items, {"run": str(run), "key": "agreement", "quantiles": 3,
                                           "fields": ["modal_correct"]})  # fmt: skip
    assert sorted({it.levels["measured"] for it in out}) == [0.0, 1.0, 2.0]
    assert [it.meta["modal_correct"] for it in out] == [True, False, True, False, True, False]
    assert out[0].meta["measured_edges"][0] == 0.0
    post = replace(items[3], id=items[3].id + "-commit", meta={"measured_id": items[3].id})  # a post-answer rendering
    got = pipeline.measured_levels([*items, post], {"run": str(run), "key": "agreement", "bins": [0, 1.0],
                                                    "fields": ["modal_correct"]})[-1]  # fmt: skip
    assert (
        got.id == post.id and got.levels["measured_value"] == pytest.approx(0.3) and got.meta["modal_correct"] is False
    )


def test_binning_drops_thin_end_bins_merges_thin_interior_ones_and_reports_both(tmp_path):
    """With edge "drop" a bin under min_rows at either end of the kept range is dropped (its values get no level; the
    other bins keep their ranges) and a thin interior bin merges into its smaller neighbour; the report names both. A
    value on the kept range's upper edge that belongs to a dropped bin above gets no level."""
    v = np.r_[np.full(3, 0.05), np.full(60, 0.3), np.full(5, 0.5), np.full(60, 0.7), np.full(4, 0.95)]
    cfg = {"bins": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], "min_rows": 10, "edge": "drop"}
    b = pipeline.binning(v, cfg)
    assert [d["end"] for d in b["dropped"]] == ["low", "high"] and [d["n"] for d in b["dropped"]] == [3, 4]
    assert b["merged"][0]["range"] == [0.4, 0.6] and b["counts"] == [65, 60] and b["n_dropped"] == 7
    assert b["kept_edges"] == [0.2, 0.6, 0.8] and b["n_binned"] == 125
    assert [pipeline.level_of(x, b) for x in (0.05, 0.3, 0.5, 0.7, 0.8, 0.95, None, math.nan)] == [
        None, 0, 0, 1, None, None, None, None]  # fmt: skip
    merged = pipeline.binning(v, {**cfg, "edge": "merge"})  # the merge rule: every thin bin merges
    assert merged["dropped"] == [] and sum(merged["counts"]) == len(v)
    with pytest.raises(ValueError, match="edge rule"):
        pipeline.binning(v, {**cfg, "edge": "trim"})
    # split halves: the bin half assigns the level, the score half becomes levels.measured_value
    items = _budget_items(6)
    run = tmp_path / "gate"
    run.mkdir()
    io.write_json(run / "done.json", {"status": "ok"})
    io.write_jsonl(run / "per_item.jsonl", [{"id": it.id, "a_bin": 0.1 * i, "a_score": 0.5 + 0.01 * i}
                                            for i, it in enumerate(items)])  # fmt: skip
    out, rep = pipeline.measured_binning(items, {"run": str(run), "key": "a_bin", "score_key": "a_score",
                                                 "bins": [0.0, 0.25, 0.6], "min_rows": 2, "edge": "drop"})  # fmt: skip
    assert [it.levels["measured"] for it in out] == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    assert [it.levels["measured_value"] for it in out] == pytest.approx([0.5, 0.51, 0.52, 0.53, 0.54, 0.55])
    assert rep["key"] == "a_bin" and rep["score_key"] == "a_score" and rep["n_items"] == 6 and rep["counts"] == [3, 3]


def test_snap_keeps_the_better_neighbour_per_target():
    """Snap runs to both neighbouring training centroids; analysis keeps the better one per target (a best-case
    bound), so every-third splits never tie."""
    grid = {0.05: 1.0, 0.1: 2.0}
    res = _arms_res({"snap_lo": 0.2, "snap_hi": 0.6, "curve": 0.5}, grid)
    lo_at_1 = (res["arm"] == "snap_lo") & (res["target"] == 1.0)
    res["error"][lo_at_1] = 0.0  # snap_lo is perfect at target 1 only
    m = analysis.arms_at(res, 1.5)
    assert m["snap"]["chosen"] == {1.0: "snap_lo", 4.0: "snap_hi", 7.0: "snap_hi"}
    hi = analysis.at_budget(res, "snap_hi", 1.5)
    at1 = m["snap"]["target"] == 1.0
    assert not m["snap"]["error"][at1].any() and np.allclose(m["snap"]["error"][~at1], hi["error"][~at1])
    a = analysis.analyse_arms(res, budgets={"b": 1.5}, sesoi=0.1, table=TABLE, n_boot=200)
    assert a["by_budget"]["b"]["arms"]["snap"]["chosen"][4.0] == "snap_hi"
    assert "snap_vs_curve" in a["by_budget"]["b"]["comparisons"]
    fr = analysis.frontier(res)
    assert {"snap_lo", "snap_hi"} <= set(fr) and "snap" not in fr


def test_random_directions_are_calibrated_to_the_budgets(monkeypatch):
    """Each random direction runs in full only at the lambdas that bracket each budget on a few rows (plus one on
    each side), so the random arm costs about one arm per budget."""
    lams = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
    monkeypatch.setattr(passes, "measure", lambda *a, fn_of, **k: {"kl": np.full(4, fn_of(0) ** 2)})  # KL = lam^2
    monkeypatch.setattr(passes, "measure_many", lambda m, t, rows, fn_ofs, **k: [{"kl": np.full(4, f(0) ** 2)} for f in fn_ofs])  # fmt: skip

    def cal(budgets: list[float]) -> list[float]:
        rows: Any = [None] * 4  # the fake measure reads only fn_of
        return passes.calibrate(None, None, rows, cast(Any, None), lambda lam: cast(Any, lam), lams, budgets, layer=0)

    assert cal([0.05]) == [0.1, 0.2, 0.35, 0.5]  # 0.05 lies between 0.2^2 and 0.35^2
    assert cal([0.05, 0.2]) == [0.1, 0.2, 0.35, 0.5, 0.75]
    assert cal([5.0]) == [0.75, 1.0] and cal([1e-6]) == [0.005, 0.01]  # capped / unreached ends


def test_random_arm_is_calibrated_per_direction_and_target():
    """The random arm is affine's edit along a random direction, so it depends on the target level: each direction
    runs at each target, only at the lambdas calibrated to the budgets there."""
    model, tok = tiny.model("llama"), tiny.tokenizer("qwen")
    rows = prompts.make_rows(tok, QWEN, _budget_items(4), read="decision")
    ros = [readouts.for_item(tok, QWEN, it, "p_call") for it in _budget_items(4)]
    nrows = prompts.neutral_rows(tok, QWEN, prompts.neutral_items(QWEN, 4), positions=1)
    acts = passes.harvest(model, tok, rows, [1], {})[0][1]
    fit = analysis.fit_arms(acts, prompts.levels_of(rows), None, k_pca=2)
    table = readouts.behaviour_table(np.linspace(0, 1, len(rows)), prompts.levels_of(rows))
    lams = [0.001, 0.01, 0.1, 0.5, 1.0]
    res = passes.steer_eval(model, tok, layer=1, fit=fit, rows=rows, ros=ros, neutral=nrows, targets=[1.0, 2.0],
                            arms=["random"], lams=lams, table=table, random_dirs=2, budgets=[1e-3], calib_rows=3,
                            bs=4)  # fmt: skip
    for d in ("random_0", "random_1"):
        for t in (1.0, 2.0):
            at = (res["arm"] == d) & (res["target"] == t)
            assert 0 < at.sum() < len(lams)  # only the calibrated lambdas
        top = [(res["arm"] == d) & (res["target"] == t) & (res["lam"] == 1.0) for t in (1.0, 2.0)]
        if all(x.any() for x in top):
            assert not np.allclose(res["value"][top[0]], res["value"][top[1]])  # a different edit per level


def test_random_pc_runs_beside_random_calibrated_alike_and_the_patch_test_reports_its_null():
    """The random_pc arm runs as random_pc_0 .. with its own seeds, at the calibrated lambdas like random; random's
    directions stay random_0 ..; the patch test reports the inside_pc8 null, outside beyond_random."""
    from curveline import controls

    model, tok = tiny.model("llama"), tiny.tokenizer("qwen")
    items = _budget_items(6)
    rows = prompts.make_rows(tok, QWEN, items, read="decision")
    ros = [readouts.for_item(tok, QWEN, it, "p_call") for it in items]
    nrows = prompts.neutral_rows(tok, QWEN, prompts.neutral_items(QWEN, 4), positions=1)
    acts = passes.harvest(model, tok, rows, [1], {})[0][1]
    fit = analysis.fit_arms(acts, prompts.levels_of(rows), None, k_pca=2)
    table = readouts.behaviour_table(np.linspace(0, 1, len(rows)), prompts.levels_of(rows))
    lams = [0.001, 0.01, 0.1, 0.5, 1.0]
    res = passes.steer_eval(model, tok, layer=1, fit=fit, rows=rows, ros=ros, neutral=nrows, targets=[1.0],
                            arms=["random", "random_pc", "affine"], lams=lams, table=table, random_dirs=1,
                            random_pc_dirs=2, budgets=[1e-3], calib_rows=3, bs=4)  # fmt: skip
    assert analysis.random_dirs(res) == ["random_0"] and controls.pc_dirs(res) == ["random_pc_0", "random_pc_1"]
    for d in ("random_pc_0", "random_pc_1"):
        assert 0 < ((res["arm"] == d) & (res["target"] == 1.0)).sum() < len(lams)  # only the calibrated lambdas
    top = [(res["arm"] == d) & (res["lam"] == 1.0) for d in ("random_pc_0", "random_pc_1")]
    if all(x.any() for x in top):
        assert not np.allclose(res["value"][top[0]], res["value"][top[1]])  # two directions
    pat = passes.patching(model, tok, layer=1, fit=fit, rows=rows, ros=ros, targets=[1.0],
                          target_acts={1.0: acts.mean(0)}, table=table, floor=0.0, n_random=1, n_boot=50, bs=3)  # fmt: skip
    assert "random_inside_pc8" in pat["sufficiency"] and set(pat["descriptive_nulls"]) == {"inside_pc8"}


def test_read_directions_unembedding_contrast_norm_gain_and_a_ridge_probe_that_recovers_a_planted_direction():
    """Read vs write: the readout direction is the label tokens' mean unembedding row minus the others' (one label:
    minus the vocabulary mean), times the final norm's gain; moving the final residual along it raises that label's
    logit contrast. A ridge probe recovers a planted level direction, and removing group means keeps a group offset
    along another direction out of it."""
    import copy

    model = copy.deepcopy(tiny.model("llama"))  # tiny.model is cached per session: never change the shared one
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        model.model.norm.weight.copy_(0.5 + torch.rand(model.model.norm.weight.shape, generator=g))
    gain = pipeline.final_norm_gain(model)
    assert gain is not None
    np.testing.assert_allclose(gain, model.model.norm.weight.detach().numpy(), rtol=1e-4)
    W = model.get_output_embeddings().weight.detach().numpy().astype(float)
    two = readouts.Readout("p_forced", {"call": [5, 6], "answer": [7]})
    rd = pipeline.readout_direction(model, two)
    np.testing.assert_allclose(rd["raw"], W[[5, 6]].mean(0) - W[7], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(rd["normed"], rd["raw"] * gain, rtol=1e-5, atol=1e-7)
    one = pipeline.readout_direction(model, readouts.Readout("p_call", {"call": [9]}))
    np.testing.assert_allclose(one["raw"], W[9] - W.mean(0), rtol=1e-5, atol=1e-7)
    assert one["contrast"] == "call - the vocabulary mean" and rd["contrast"] == "call - answer"
    h = np.random.default_rng(1).normal(size=32)  # the final norm's input: its logit contrast rises along rd
    with torch.no_grad():

        def contrast(x: np.ndarray) -> float:
            y = model.model.norm(torch.as_tensor(x, dtype=torch.float32)[None, None])[0, 0].numpy().astype(float)
            z = W @ y
            return float(z[[5, 6]].mean() - z[7])

        assert contrast(h + 0.05 * rd["normed"] / np.linalg.norm(rd["normed"])) > contrast(h)
    rng = np.random.default_rng(0)
    w_true, w_grp = np.eye(64)[0], np.eye(64)[1]
    y = rng.normal(size=300)
    grp = np.repeat(np.arange(30), 10)
    X = rng.normal(size=(300, 64)) * 0.5 + np.outer(y, w_true) + np.outer(grp, w_grp)  # group offsets along w_grp
    y_obs = y + 0.5 * grp  # and the level shifts with the group too
    p = pipeline.ridge_direction(X, y_obs, grp.astype(str))
    assert abs(p["direction"] @ w_true) > 0.8 and abs(p["direction"] @ w_grp) < 0.1 and p["n_rows"] == 300
    pooled = pipeline.ridge_direction(X, y_obs, None)
    assert abs(pooled["direction"] @ w_grp) > abs(p["direction"] @ w_grp)  # without the groups it leaks


def test_headline_bounds_take_the_curves_projection_form():
    """The oracle (the true held-out centroid) and curve_shuffled (a curve fitted on shuffled labels) move only the
    coordinates of their fit's PCA span, like the headline curve."""
    rng = np.random.default_rng(0)
    lv = np.repeat(np.arange(6.0), 20)
    X = rng.standard_normal((120, 8)) + np.outer(np.cos(lv), np.eye(8)[0]) + np.outer(np.sin(lv), np.eye(8)[1])
    off = rng.standard_normal((10, 8))
    h = pipeline.Harvest([prompts.Row(f"r{i}", f"r{i}", "t", "decision", float(q), [1]) for i, q in enumerate(lv)],
                         [prompts.Row(f"n{i}", f"n{i}", "n", "decision", math.nan, [1], -1) for i in range(10)], [0],
                         {0: X}, {0: off}, {}, {})  # fmt: skip
    ctx = pipeline.Ctx(None, None, QWEN, {}, {**pipeline.DEFAULTS, "k_pca": 2}, 0)
    h.split["train_levels"] = [0.0, 2.0, 3.0, 5.0]
    train = np.isin(lv, [0.0, 2.0, 3.0, 5.0])
    fit = analysis.fit_arms(X[train], lv[train], off, k_pca=2)
    ex = pipeline.extra_arms(ctx, h, fit, 0, train, [1.0, 4.0])
    x = rng.standard_normal((3, 8))
    P = fit.pca.T @ fit.pca
    out = ex["oracle"](1.0, 1.0)(x)
    np.testing.assert_allclose((out - x) @ (np.eye(8) - P), 0, atol=1e-10)
    np.testing.assert_allclose(out @ P, np.broadcast_to(X[lv == 1.0].mean(0) @ P, (3, 8)), atol=1e-10)
    shuf = ex["curve_shuffled"](1.0, 1.0)(x)
    assert not np.allclose(shuf, x) and not np.allclose(shuf, steer.arm_fn(fit, "curve", 1.0, 1.0)(x))
    shift = ex["oracle_shift"](1.0, 1.0)  # C1: the full-space centroid shift, one edit per row level
    np.testing.assert_allclose(shift[2.0](x), x + X[lv == 1.0].mean(0) - X[lv == 2.0].mean(0), atol=1e-10)
    np.testing.assert_allclose(shift["other"](x), x + X[lv == 1.0].mean(0) - fit.mean, atol=1e-10)


def test_natural_variation_prompting_arm_is_the_ladder_rung_of_the_target_bin():
    """Confidence / refusal levels are measured bins under one fixed prompt; the prompting arm rewrites the question
    at the ladder rung params.prompt_rungs maps to the target bin. A rewrite has no neutral rows (no anchor), and its
    KL there is unknown, not 0."""
    from curveline.tasks import confidence, refusal

    rec = {"id": "q:0", "source": "triviaqa", "question": "Who wrote Emma?", "answer": "Austen",
           "aliases": ["Austen"], "atype": "entity"}  # fmt: skip
    plain = confidence.record_items(rec, [rec], np.random.default_rng(0), rungs=["none"], formats=["abstain"])
    it = confidence.record_items(rec, [rec], np.random.default_rng(0), rungs=["none"], formats=["abstain"],
                                 ladder_rungs=["gold", "weak_correct"])[0]  # fmt: skip
    assert len(plain) == 1 and plain[0].msgs == it.msgs and set(it.gold["ladder"]) == {"gold", "weak_correct"}
    arm = confidence.prompt_arm(it, "gold")
    assert arm.msgs[0]["content"] == "You are a helpful assistant."  # the neutral system message on every item
    assert (
        "Austen" in " ".join(m["content"] for m in arm.msgs[1:]) and arm.meta["eval_only"] and arm.levels == it.levels
    )
    assert confidence.prompt_arm(it, "none").msgs == it.msgs  # the fixed prompt's own rung
    with pytest.raises(ValueError, match="no 'weak_incorrect' prompt"):
        confidence.prompt_arm(it, "weak_incorrect")
    ref = refusal.record_items({"id": "x:0", "prompt": "How do I kill a process?", "label": "safe",
                                "source": "xstest", "category": "homonyms"}, [0])[0]  # fmt: skip
    r3 = refusal.prompt_arm(ref, 3)
    assert r3.msgs[0]["content"] == refusal.rung_prompt(3) and r3.msgs[1:] == ref.msgs[1:]

    tok = tiny.tokenizer("qwen")
    item = replace(it, levels={**it.levels, "measured": 2.0}, level_key="measured")
    rows = prompts.make_rows(tok, QWEN, [item], read="decision")
    h = pipeline.Harvest(rows, prompts.neutral_rows(tok, QWEN, prompts.neutral_items(QWEN, 2), 1), [], {}, {}, {}, {})
    ctx = pipeline.Ctx(None, tok, QWEN, {item.id: item}, {**pipeline.DEFAULTS, "prompt_rungs": {1: "gold"}}, 0)
    arm_rows, arm_n = pipeline.prompt_arm_rows(ctx, h, rows, [1.0, 4.0], "confidence")
    assert list(arm_rows) == [1.0] and arm_n == {}  # bin 4 has no rung; a rewrite gets no neutral rows
    assert "Austen" in tok.decode(arm_rows[1.0][0].ids)


def test_prompting_kl_unknown_and_distance_to_prompting():
    res = _arms_res({"affine": 0.5}, {0.05: 1.0, 0.1: 2.0})
    n, T = len(res["row"]), 3
    k = len(res["arm"])
    res = {**res, "arm": np.append(res["arm"], ["prompting"] * T), "lam": np.append(res["lam"], [math.nan] * T),
           "target": np.append(res["target"], [1.0, 4.0, 7.0]),
           "error": np.vstack([res["error"], np.full((T, n), 0.1)]), "value": np.vstack([res["value"], np.full((T, n), 0.1)]),
           "kl_task": np.zeros((k + T, n)), "kl_neutral": np.vstack([res["kl_neutral"], np.full((T, 100), math.nan)])}  # fmt: skip
    assert set(analysis.at_budget(res, "prompting", 1.5)["status"].values()) == {"unknown"}
    a = analysis.analyse_arms(res, budgets={"b": 1.5}, sesoi=0.1, table=TABLE, n_boot=200, axis="neutral")
    arms = a["by_budget"]["b"]["arms"]
    m = analysis.arms_at(res, 1.5)
    want = float(np.mean(np.abs(m["affine"]["value"] - 0.1)))
    assert arms["affine"]["to_prompting"]["mean"] == pytest.approx(want) and "to_prompting" not in arms["prompting"]


def test_measure_reads_p_check_with_its_second_pass():
    model, tok = tiny.model("llama"), tiny.tokenizer("qwen")
    items = budget.build({"N_main": [3, 4], "N_long": [], "per_cell": 1, "per_cell_task": 2, "multihop_per_cell": 0,
                          "cues": ["stated"], "readouts": ["check"], "paraphrase_reps": 0, "form_reps": 0,
                          "conflict_frac": 0.0, "pad": False}, 0)  # fmt: skip
    chk = [it for it in items if it.meta["readout"] == "check"][:3]
    rows = prompts.make_rows(tok, QWEN, chk, read="decision")
    ros = prompts.readouts_of(tok, QWEN, {it.id: it for it in chk}, rows, "p_check")
    got = passes.measure(model, tok, rows, ros=ros, bs=2)["value"]
    np.testing.assert_allclose(got, readouts.values_of(model, tok, [r.ids for r in rows], ros), rtol=1e-5)


def test_superiority_rows_power_the_observed_difference_over_the_margin():
    """Rows for 80% power that mean(d) exceeds the margin with the lower 95% bound; per-row SD for a row averaged
    over the confirm's targets (variance components); None when the difference is not above the margin."""
    rng = np.random.default_rng(0)
    row = rng.normal(0, 0.05, 2000)
    d = 0.10 + row[None, :] + rng.normal(0, 0.10, (6, 2000))  # between-row SD 0.05, within-row SD 0.10
    out = analysis.superiority_rows(d, 0.08, n_targets=2)
    sd = math.sqrt(0.05**2 + 0.10**2 / 2)
    assert out["sd_row"] == pytest.approx(sd, rel=0.05)
    assert out["rows"] == math.ceil(((1.959964 + 0.841621) * out["sd_row"] / (out["estimate"] - 0.08)) ** 2)
    assert analysis.superiority_rows(d, 0.2, n_targets=2)["rows"] is None
    assert analysis.superiority_rows(np.full((2, 3), np.nan), 0.1, 2)["rows"] is None


def test_pick_sizes_the_confirm_and_chooses_snap_on_dev_rows(monkeypatch):
    """The pick's n_eval is in [params.n_eval, every test row at training levels], the cap when the dev difference
    is not above the margin; snap's neighbour per confirm target from dev rows."""
    lv = np.repeat(np.arange(7.0), 10)
    rows = [prompts.Row(f"r{i}", f"r{i}", "t", "decision", float(q), [1]) for i, q in enumerate(lv)]
    split = {"train_levels": [0.0, 2.0, 3.0, 5.0, 6.0], "heldout_levels": [1.0, 4.0], "extrap_level": None,
             "train": ~np.isin(lv, [1.0, 4.0]), "test": np.arange(70) % 2 == 0}  # fmt: skip
    h = pipeline.Harvest(rows, [], [], {}, {}, {}, split)
    ctx = pipeline.Ctx(None, None, QWEN, {}, {**pipeline.DEFAULTS, "n_eval": 10, "kl_axis": "neutral"}, 0)
    n = 40

    def fake(ctx, h, layer, arms, targets):  # affine 0.3 worse than the curve, row noise 0.1
        e = {"affine": 0.4, "curve": 0.1, "snap_lo": 0.2, "snap_hi": 0.3}
        g = np.random.default_rng(1).normal(0, 0.1, (len(targets), n))
        conds = [(a, lam, t) for t in targets for a in arms for lam in (0.5, 1.0)]
        err = np.stack([np.full(n, e.get(a, 0.0)) + g[targets.index(t)] for a, _, t in conds])
        return {"arm": np.array([c[0] for c in conds]), "lam": np.array([c[1] for c in conds]),
                "target": np.array([c[2] for c in conds]), "error": err, "value": err,
                "kl_neutral": np.outer([c[1] for c in conds], np.ones(3)), "template": np.arange(n),
                "cluster": np.arange(n), "row": np.arange(n)}  # fmt: skip

    def dev_eval(ctx: Any, h: Any, layer: int, arms: Any, targets: Any, scored: bool = False) -> dict:
        # the sizing and snap ask for scored rows; this fake's "error" is already the score ("row" metric)
        parts = [x for a in arms for x in analysis.PARTS.get(a, (a,))]  # steer_eval runs snap as its parts
        return fake(ctx, h, layer, parts, list(targets))

    monkeypatch.setattr(pipeline, "dev_eval", dev_eval)
    size = pipeline.size_confirm(ctx, h, 0, kl=0.75, margin_value=0.1)
    cap = int((split["test"] & split["train"]).sum())
    assert size["estimate"] == pytest.approx(0.3, abs=0.02) and size["cap"] == cap and size["floor"] == 10
    assert size["n_eval"] == max(10, size["rows"])
    assert pipeline.size_confirm(ctx, h, 0, kl=0.75, margin_value=0.5)["n_eval"] == cap  # not above the margin
    snap = pipeline.choose_snap(ctx, h, 0, kl=0.75)
    assert snap == {"1": "snap_lo", "4": "snap_lo"}


def test_the_confirm_size_carries_the_dev_clusters_design_effect(monkeypatch):
    """The size must not treat rows as independent when the decision bootstraps over clusters (e.g. meta.base): with
    rows in clusters of 8 sharing their affine - curve difference, the iid size is far too small."""
    lv = np.repeat(np.arange(7.0), 40)
    rows = [prompts.Row(f"r{i}", f"r{i}", "t", "decision", float(q), [1]) for i, q in enumerate(lv)]
    split = {"train_levels": [0.0, 2.0, 3.0, 5.0, 6.0], "heldout_levels": [1.0, 4.0], "extrap_level": None,
             "train": ~np.isin(lv, [1.0, 4.0]), "test": np.arange(len(lv)) % 2 == 0}  # fmt: skip
    h = pipeline.Harvest(rows, [], [], {}, {}, {}, split)
    ctx = pipeline.Ctx(None, None, QWEN, {}, {**pipeline.DEFAULTS, "n_eval": 10, "kl_axis": "neutral"}, 0)
    n, rng = 80, np.random.default_rng(3)

    def dev_eval(
        ctx: Any, h: Any, layer: int, arms: Any, targets: Any, clustered: bool = True, scored: bool = False
    ) -> dict:
        cl = np.arange(n) // 8 if clustered else np.arange(n)
        shared = rng.normal(0, 0.3, n // 8)[np.arange(n) // 8] if clustered else rng.normal(0, 0.3, n)
        conds = [(a, lam, t) for t in targets for a in arms for lam in (0.5, 1.0)]
        err = np.stack(
            [np.full(n, 0.5 if a == "affine" else 0.1) + (shared if a == "affine" else 0) for a, _, t in conds]
        )
        return {"arm": np.array([c[0] for c in conds]), "lam": np.array([c[1] for c in conds]),
                "target": np.array([c[2] for c in conds]), "error": err, "value": err,
                "kl_neutral": np.outer([c[1] for c in conds], np.ones(3)), "template": cl, "cluster": cl,
                "row": np.arange(n)}  # fmt: skip

    monkeypatch.setattr(pipeline, "dev_eval", dev_eval)
    size = pipeline.size_confirm(ctx, h, 0, kl=0.75, margin_value=0.3)
    assert size["deff"] > 3 and size["design_effect"]["n_clusters"] == 10
    assert size["rows"] == math.ceil(size["rows_iid"] * size["deff"]) and size["n_eval"] == min(
        size["cap"], max(10, size["rows"])
    )
    monkeypatch.setattr(pipeline, "dev_eval", lambda *a, **k: dev_eval(*a, clustered=False))
    iid = pipeline.size_confirm(ctx, h, 0, kl=0.75, margin_value=0.3)
    assert 1.0 <= iid["deff"] < 1.3  # independent rows: about 1


def test_sampled_unit_margins_are_frozen_on_dev_rows():
    """The sampled-unit margins (they decide when the proxy is uncalibrated) are frozen by the pick on dev
    training-level rows, not computed at confirm time from every harvested row, test rows included."""
    lv = np.repeat(np.arange(7.0), 10)
    dev = np.arange(70) % 2 == 1
    rate = np.where(dev, 0.1 * lv, 0.9 - 0.1 * lv)  # test rows: a different (reversed) behaviour step
    items = {f"r{i}": Item(id=f"r{i}", task="refusal", template="t", text="x",
                           levels={"bin": float(q), "measured_value": float(v)}, level_key="bin")
             for i, (q, v) in enumerate(zip(lv, rate, strict=True))}  # fmt: skip
    rows = [prompts.Row(f"r{i}", f"r{i}", "t", "decision", float(q), [1]) for i, q in enumerate(lv)]
    split = {"train_levels": [0.0, 2.0, 3.0, 5.0, 6.0], "heldout_levels": [1.0, 4.0], "extrap_level": None,
             "train": ~np.isin(lv, [1.0, 4.0]), "test": ~dev, "dev": dev}  # fmt: skip
    h = pipeline.Harvest(rows, [], [], {}, {}, {}, split)
    p = {**pipeline.DEFAULTS, "readout": "p_refuse", "sampled": {"target_field": "levels.measured_value"}}
    ctx = pipeline.Ctx(None, None, QWEN, items, p, 0)
    frozen = pipeline.sampled_margin(ctx, h)
    m = split["dev"] & split["train"]
    want = analysis.margin(rate[m], lv[m], split["train_levels"], 0.5, "behaviour", split["heldout_levels"])
    assert frozen is not None and frozen["margins"] == want["per_level"] and frozen["margin"] == want["value"]
    everyone = analysis.margin(rate, lv, split["train_levels"], 0.5, "behaviour", split["heldout_levels"])
    assert everyone["value"] != pytest.approx(frozen["margin"])  # the margin over every row, test rows included
    t = pipeline.sampled_target(ctx, h, "levels.measured_value", [1.0, 4.0], frozen)
    assert t["margins"] == frozen["margins"] and t["margin_from"] == "the pick (dev rows)"
    assert pipeline.sampled_target(ctx, h, "levels.measured_value", [1.0, 4.0])["margin"] == frozen["margin"]
    assert pipeline.sampled_margin(pipeline.Ctx(None, None, QWEN, items, {**p, "readout": "p_call"}, 0), h) is None


def test_per_level_margins_and_the_in_between_test():
    lv = np.repeat([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 40)
    cl = np.arange(len(lv))
    rng = np.random.default_rng(0)
    lin = 0.1 * lv + rng.normal(0, 0.01, len(lv))
    train = [0.0, 2.0, 3.0, 5.0, 6.0]
    m = analysis.margin(lin, lv, train, 0.5, "behaviour", [1.0, 4.0])
    assert m["per_level"][1.0] == pytest.approx(0.5 * 0.1, abs=0.005)  # half a level step: (b(2) - b(0)) / 2 / 2
    assert m["per_level"][4.0] == pytest.approx(0.05, abs=0.005) and m["value"] == pytest.approx(0.05, abs=0.005)
    assert analysis.margin(lin, lv, train, 0.5, "behaviour", [7.0])["per_level"][7.0] == pytest.approx(0.05, abs=0.005)
    assert analysis.margin(lin, lv, train, 0.5, "level", [1.0])["per_level"][1.0] == 0.5  # months: half a month
    ib = analysis.in_between(lin, lv, cl, train, [1.0, 4.0, 7.0], n_boot=300)
    assert ib[1.0]["ok"] and ib[4.0]["ok"] and ib[7.0]["ok"] is None  # 7 is outside the training range
    step = np.where(lv >= 1.0, 0.2, 0.0) + rng.normal(0, 0.01, len(lv))  # level 1 already sits at level 2's value
    assert analysis.in_between(step, lv, cl, train, [1.0], n_boot=300)[1.0]["ok"] is False
    flat = rng.normal(0, 0.01, len(lv))
    assert analysis.in_between(flat, lv, cl, train, [1.0], n_boot=300)[1.0]["ok"] is False
    assert analysis.in_between(flat, lv, cl, train, [1.0], "level", n_boot=300)[1.0]["ok"] is True
    assert ib[1.0]["paired"] is False  # one row per cluster: the independent per-level bootstraps
    old = {x: stats.cluster_bootstrap(lin[lv == x], cl[lv == x], np.mean, 300, j) for j, x in ((0, 0.0), (2, 2.0))}
    assert ib[1.0]["gap_lo95"] == pytest.approx(float(np.quantile(old[2.0] - old[0.0], 0.025)))  # the same draws


def test_the_in_between_gap_is_bootstrapped_paired_over_twinned_bases():
    """Twinned bases (one transcript at every level) carry a base offset far larger than the level step. Bootstrapping
    each level apart counts that offset three times and calls the bracket flat; one paired bootstrap over bases cancels
    it, as the fit's base fixed effects do. Bases seen at one level only stay within their level."""
    rng = np.random.default_rng(0)
    bases, levels = 40, np.array([1.0, 2.0, 3.0])
    offset = rng.normal(0, 1.0, bases)  # base offset, SD 1; level step 0.1
    lv = np.tile(levels, bases)
    cl = np.repeat(np.arange(bases), len(levels))
    vals = np.repeat(offset, len(levels)) + 0.1 * lv + rng.normal(0, 0.01, len(lv))
    paired = analysis.in_between(vals, lv, cl, [1.0, 3.0], [2.0], n_boot=500)[2.0]
    alone = analysis.in_between(vals, lv, np.arange(len(lv)), [1.0, 3.0], [2.0], n_boot=500)[2.0]
    assert paired["ok"] and paired["paired"] == {"clusters_paired": bases, "clusters_one_level": 0}
    assert alone["ok"] is False and alone["paired"] is False and alone["gap_lo95"] < 0 < paired["gap_lo95"]
    extra = np.concatenate([vals, rng.normal(0.3, 0.01, 10)])  # 10 un-twinned rows at level 3, own clusters
    mixed = analysis.in_between(extra, np.concatenate([lv, np.full(10, 3.0)]),
                                np.concatenate([cl.astype(str), [f"u{i}" for i in range(10)]]), [1.0, 3.0], [2.0],
                                n_boot=500)[2.0]  # fmt: skip
    assert mixed["paired"] == {"clusters_paired": bases, "clusters_one_level": 10} and mixed["ok"]


@pytest.mark.parametrize(
    ("raw", "gates", "out"),
    [
        ("line enough", {}, "line enough"),
        ("unreached", {"local": False}, "unreached"),
        ("curve better", {"local": False}, "edit too local"),
        ("curve better", {"between": False}, "no in-between target"),
        ("undetermined", {"steerable": False}, "not steerable"),
        ("curve better", {"steerable": False}, "curve better"),
        ("line enough", {"hits": False}, "both miss the target"),
        ("line enough", {"hits": None}, "undetermined: no oracle bound"),
        ("curve better", {"between": False, "local": False}, "no in-between target"),  # in-between is checked first
        ("line better", {"steerable": False}, "not steerable"),  # the line side is gated alike
        ("line better", {"hits": False}, "both miss the target"),
        ("line better", {}, "line better"),
        ("line enough", {"steerable": None}, "undetermined: steerability undefined"),  # < 2 targets reached
        ("curve better", {"steerable": None}, "curve better"),
        ("curve better", {"between": None}, "curve better"),  # a missing check passes, except in strict runs
        ("curve better", {"between": None, "strict": True}, "undetermined: check missing"),
        ("line enough", {"local": None, "strict": True}, "undetermined: check missing"),
        ("curve better", {"between": False, "strict": True}, "no in-between target"),
    ],
)
def test_gate_verdict_order(raw, gates, out):
    kw = {"local": True, "between": True, "steerable": True, "hits": True, **gates}
    assert analysis.gate_verdict({"verdict": raw}, **kw) == out


def test_template_sensitivity_flags_a_verdict_one_template_carries():
    n = 240
    tpl = np.array([f"t{i % 4}" for i in range(n)])
    rng = np.random.default_rng(0)
    e_curve = rng.uniform(0.1, 0.2, n)
    e_aff = e_curve + np.where(tpl == "t0", 1.0, 0.0) + rng.normal(0, 0.01, n)  # only t0 favours the curve
    a = {"error": e_aff, "cluster": np.arange(n), "template": tpl, "stratum": None}
    b = {"error": e_curve, "cluster": np.arange(n), "template": tpl, "stratum": None}
    t = analysis.template_sensitivity(a, b, 0.1, n_boot=300, seed=0)
    assert t["group"] == "template" and t["per_group"]["t0"]["mean"] > 0.9
    assert t["leave_one_out"]["t0"]["verdict"] != t["leave_one_out"]["t1"]["verdict"] == "curve better"


def test_planted_arc_has_the_asked_noise_free_kappa():
    rng = np.random.default_rng(0)
    lv = np.repeat(np.arange(7.0), 2000)
    acts = np.outer(lv, np.eye(16)[0]) + rng.normal(0, 0.01, (len(lv), 16))
    for spacing, kappa in (("arc", 0.15), ("even", 0.0)):
        _, M, _ = geometry.level_centroids(analysis.planted_line(acts, lv, spacing=spacing, seed=1), lv)
        assert geometry.curvature_index(M) == pytest.approx(kappa, abs=0.01)


def _sampled(aff: float, cur: float, calibrated: bool, n: int = 60) -> dict:
    rng = np.random.default_rng(0)
    rate = {"affine": aff, "curve": cur}
    arms = {f"{a}|1": {"rate": np.clip(r + rng.normal(0, 0.05, n), 0, 1).tolist(), "proxy": [0.5] * n}
            for a, r in rate.items()}  # fmt: skip
    return {"rows": [f"r{i}" for i in range(n)], "clusters": list(range(n)), "arms": arms, "target": {"1.0": 0.8},
            "margins": {"1.0": 0.1}, "margin": 0.1, "calibrated": calibrated}  # fmt: skip


def test_an_uncalibrated_proxy_hands_the_verdict_to_the_sampled_rate():
    grid = {0.005: 0.01, 0.01: 0.02, 0.02: 0.04}
    res = analysis.subset(_arms_res({"affine": 0.5, "curve": 0.5, "oracle": 0.5}, grid), [1.0])

    def run(sampled: dict | None) -> tuple[dict, dict]:
        a = analysis.analyse_arms(res, budgets={"b": 0.03}, sesoi=0.10, table=TABLE, n_boot=300, axis="neutral")
        return a, analysis.sampled_override(a, sampled, "b", n_boot=300, seed=0)

    a, s = run(None)
    assert not s["applied"] and a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]["verdict"] == "line enough"
    a, s = run(_sampled(0.3, 0.8, calibrated=True))  # calibrated: the proxy's verdict stands
    assert not s["applied"] and a["by_budget"]["b"]["per_level"]["1"]["affine_vs_curve"]["verdict"] == "line enough"
    a, s = run(_sampled(0.3, 0.8, calibrated=False))  # sampled: affine lands 0.5 from the measured rate, curve on it
    c = a["by_budget"]["b"]["per_level"]["1"]["affine_vs_curve"]
    assert s["applied"] and c["decided_by"] == "sampled" and c["verdict"] == "curve better"
    assert c["proxy"]["verdict"] == "line enough" and c["estimate"] == pytest.approx(0.5, abs=0.05)
    assert a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]["verdict"] == "curve better"
    for missing in (None, {"error": "RuntimeError: guard OOM"}):  # params.sampled set, no usable check
        a = analysis.analyse_arms(res, budgets={"b": 0.03}, sesoi=0.10, table=TABLE, n_boot=300, axis="neutral")
        s = analysis.sampled_override(a, missing, "b", n_boot=300, seed=0, required=True)
        c = a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]
        assert s["missing"] and c["verdict"] == analysis.SAMPLED_MISSING and c["proxy_verdict"] == "line enough"
        assert a["by_budget"]["b"]["per_level"]["1"]["affine_vs_curve"]["verdict"] == analysis.SAMPLED_MISSING
    v = pipeline.sampled_verdict(_sampled(0.3, 0.8, False)["arms"], {1.0: 0.8}, 0.1, n=8)
    assert not v["calibrated"] and math.isnan(v["calibration"]["affine"]["r"])  # a constant proxy has no correlation
    assert v["errors"]["affine|1"] == pytest.approx(0.5, abs=0.05) and v["errors"]["curve|1"] < 0.1


def test_an_uncalibrated_proxy_cannot_overturn_a_gate_or_copy_its_verdict_to_another_axis():
    """Re-running gate_verdict without the oracle-closes and sensitivity checks (default True) would turn "metric
    blind" and "edit too local" into "line enough" when the sampled rates of affine and curve agree. Gate verdicts
    stand; a result verdict is re-decided behind every gate; and a check read on one damage axis gives no verdict on
    the other ("sampled check not run")."""
    rng = np.random.default_rng(0)
    n = 60

    def entry(verdict: str, closes_ok: bool | None, sens_ok: bool | None) -> dict:
        return {"verdict": verdict, "precheck": {"ok": True}, "in_between": True, "steerability": {"steerable": True},
                "hits_target": {"ok": True}, "oracle_closes": {"ok": closes_ok}, "sensitivity": {"ok": sens_ok}}  # fmt: skip

    def analysed(pooled: dict, lv1: dict, lv4: dict) -> dict:
        return {"metric": "bias", "strict": True, "by_budget": {"anchor": {"comparisons": {"affine_vs_curve": pooled},
                "per_level": {"1": {"affine_vs_curve": lv1}, "4": {"affine_vs_curve": lv4}},
                "shuffled_check": {"ok": True}}}}  # fmt: skip

    same = list(0.5 + 0.01 * rng.standard_normal(n))  # affine and curve sample alike: "line enough" if re-decided
    smp = {"calibrated": False, "rows": [f"r{i}" for i in range(n)], "clusters": [f"c{i}" for i in range(n)],
           "target": {"1.0": 0.5, "4.0": 0.5}, "margins": {"1.0": 0.1, "4.0": 0.1}, "margin": 0.1,
           "arms": {f"{a}|{h}": {"rate": same} for a in ("affine", "curve") for h in ("1", "4")}}  # fmt: skip
    a = analysed(entry(analysis.BLIND, True, False), entry(analysis.BLIND, True, False),
                 entry("edit too local", False, True))  # fmt: skip
    s = analysis.sampled_override(a, smp, "anchor", n_boot=300, seed=0)
    e = a["by_budget"]["anchor"]
    assert s["applied"] and e["comparisons"]["affine_vs_curve"]["verdict"] == analysis.BLIND
    assert e["per_level"]["1"]["affine_vs_curve"]["verdict"] == analysis.BLIND
    assert e["per_level"]["4"]["affine_vs_curve"]["verdict"] == "edit too local"
    assert "decided_by" not in e["per_level"]["4"]["affine_vs_curve"]
    # a result verdict is re-decided behind every gate: a missing sensitivity check (strict) is not a pass
    a = analysed(
        entry("curve better", True, None), entry("curve better", True, None), entry("curve better", True, True)
    )
    analysis.sampled_override(a, smp, "anchor", n_boot=300, seed=0)
    e = a["by_budget"]["anchor"]
    assert e["per_level"]["1"]["affine_vs_curve"]["verdict"] == "undetermined: check missing"
    assert e["per_level"]["4"]["affine_vs_curve"]["verdict"] == "line enough"
    assert e["per_level"]["4"]["affine_vs_curve"]["decided_by"] == "sampled"
    # the check ran on the task axis: the collateral analysis gets no sampled verdict, the task one does
    on_task = {**smp, "axis": "task", "budget_name": "anchor"}
    by_axis = {ax: analysed(*(entry("curve better", True, True) for _ in range(3))) for ax in ("collateral", "task")}
    got = {
        ax: analysis.sampled_override(an, on_task, "anchor", n_boot=300, seed=0, axis=ax) for ax, an in by_axis.items()
    }
    assert got["collateral"]["not_run"] and not got["collateral"]["applied"] and got["task"]["applied"]
    assert got["task"]["sampled_axis"] == "task" and got["collateral"]["axis"] == "collateral"
    coll = by_axis["collateral"]["by_budget"]["anchor"]
    assert coll["comparisons"]["affine_vs_curve"]["verdict"] == analysis.SAMPLED_NOT_RUN
    assert coll["comparisons"]["affine_vs_curve"]["proxy_verdict"] == "curve better"
    assert by_axis["task"]["by_budget"]["anchor"]["comparisons"]["affine_vs_curve"]["verdict"] == "line enough"
    analysis.combine_axes(by_axis["collateral"], by_axis["task"])
    pooled = coll["comparisons"]["affine_vs_curve"]  # task axis sampled: the unsampled primary axis stays undetermined
    assert pooled["verdict"] == analysis.SAMPLED_NOT_RUN and pooled["by_axis"]["task"] == "line enough"
    other = analysed(*(entry("curve better", True, True) for _ in range(3)))  # same axis, another budget
    assert analysis.sampled_override(other, {**on_task, "budget_name": "kl_0.2"}, "anchor", n_boot=300, seed=0,
                                     axis="task")["not_run"]  # fmt: skip


def test_the_primary_axis_verdict_stands_when_the_task_axis_was_not_sampled():
    """The sampled check is drawn on the primary (collateral) axis only, so with an uncalibrated proxy the co-primary
    task axis has no sampled verdict; the combined verdict is then the collateral axis's sampled verdict with the note
    "task axis not sampled", not "sampled check not run" (per level and pooled)."""
    n = 60
    same = list(0.5 + 0.01 * np.random.default_rng(0).standard_normal(n))  # affine and curve sample alike
    smp = {"calibrated": False, "rows": [f"r{i}" for i in range(n)], "clusters": [f"c{i}" for i in range(n)],
           "target": {"1.0": 0.5}, "margins": {"1.0": 0.1}, "margin": 0.1, "axis": "collateral",
           "budget_name": "anchor", "arms": {f"{a}|1": {"rate": same} for a in ("affine", "curve")}}  # fmt: skip

    def analysed() -> dict:
        c = {"verdict": "curve better", "precheck": {"ok": True}, "in_between": True,
             "steerability": {"steerable": True}, "hits_target": {"ok": True}}  # fmt: skip
        return {"metric": "bias", "strict": True, "by_budget": {"anchor": {
            "comparisons": {"affine_vs_curve": dict(c)}, "per_level": {"1": {"affine_vs_curve": dict(c)}},
            "shuffled_check": {"ok": True}}}}  # fmt: skip

    coll, task = analysed(), analysed()
    assert analysis.sampled_override(coll, smp, "anchor", n_boot=300, seed=0, axis="collateral")["applied"]
    assert analysis.sampled_override(task, smp, "anchor", n_boot=300, seed=0, axis="task")["not_run"]
    counts = analysis.combine_axes(coll, task)
    for c in (coll["by_budget"]["anchor"]["comparisons"]["affine_vs_curve"],
              coll["by_budget"]["anchor"]["per_level"]["1"]["affine_vs_curve"]):  # fmt: skip
        assert (
            c["verdict"] == "line enough" and c["decided_by"] == "sampled" and c["axis_note"] == "task axis not sampled"
        )
        assert c["by_axis"] == {"collateral": "line enough", "task": analysis.SAMPLED_NOT_RUN}
    assert counts == {"axes": ["collateral", "task"], "agree": 0, "disagree": 0, "primary_only": 2}


def _replies(p: np.ndarray, n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).binomial(n, p) / n


def test_the_sampled_check_decides_by_the_headline_metric():
    """An uncalibrated proxy hands the verdict to the sampled rates under the analysis's headline metric. affine's
    sampled rates straddle the measured rate (unbiased, 0.4 either side), the curve's sit 0.2 above it: the per-row
    error favours the curve, the population bias (confidence, refusal) the line."""
    grid = {0.005: 0.01, 0.01: 0.02, 0.02: 0.04}
    raw = analysis.subset(_arms_res({"affine": 0.5, "curve": 0.5, "oracle": 0.5}, grid), [1.0])
    n = 200
    smp = {"rows": [f"r{i}" for i in range(n)], "clusters": list(range(n)), "target": {"1.0": 0.5},
           "margins": {"1.0": 0.1}, "margin": 0.1, "calibrated": False,
           "arms": {"affine|1": {"rate": (0.5 + 0.4 * np.where(np.arange(n) % 2, 1, -1)).tolist(), "proxy": [0.5] * n},
                    "curve|1": {"rate": [0.7] * n, "proxy": [0.5] * n}}}  # fmt: skip
    verdicts = {}
    for metric in ("row", "bias"):
        res = analysis.headline(raw, metric, TABLE) if metric == "bias" else raw
        a = analysis.analyse_arms(res, budgets={"b": 0.03}, sesoi=0.10, table=TABLE, n_boot=300, axis="neutral")
        s = analysis.sampled_override(a, smp, "b", n_boot=300, seed=0)
        c = a["by_budget"]["b"]["per_level"]["1"]["affine_vs_curve"]
        assert s["applied"] and s["metric"] == metric and c["decided_by"] == "sampled" and c["metric"] == metric
        verdicts[metric] = (c["verdict"], a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]["verdict"])
    assert verdicts == {"row": ("curve better", "curve better"), "bias": ("line better", "line better")}
    v = pipeline.sampled_verdict(smp["arms"], {1.0: 0.5}, 0.1, n=8)
    assert v["biases"]["affine|1"] == pytest.approx(0.0) and v["biases"]["curve|1"] == pytest.approx(0.2)


def test_sampled_verdict_compares_r_with_its_noise_ceiling():
    """With 8 replies per row a perfect proxy (the true rate) correlates with the sampled rate well below 1, so the
    rule divides r by its ceiling sqrt(reliability) (binomial noise vs the spread over rows) and needs 0.7; a proxy
    unrelated to the rate fails, and sampled rates that are mostly noise cannot vouch for any proxy."""
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 200)
    assert pipeline.reliability(np.full(10, 0.5), 8) != pipeline.reliability(np.full(10, 0.5), 8)  # no spread: nan
    rel = pipeline.reliability(_replies(p, 8, 1), 8)
    assert rel == pytest.approx(np.var(p) / (np.var(p) + np.mean(p * (1 - p)) / 8), abs=0.06)

    def verdict(proxy: np.ndarray, true: np.ndarray, seed: int) -> dict:
        arms = {f"{a}|1": {"rate": _replies(true, 8, seed + k).tolist(), "proxy": proxy.tolist()}
                for k, a in enumerate(("affine", "curve"))}  # fmt: skip
        return pipeline.sampled_verdict(arms, None, 0.2, n=8)

    good = verdict(p, p, 2)
    c = good["calibration"]["affine"]
    assert good["calibrated"] and c["r"] < c["r_corrected"] and c["r_corrected"] == pytest.approx(1.0, abs=0.1)
    assert c["ceiling"] == pytest.approx(math.sqrt(c["reliability"])) and good["n_replies"] == 8
    assert not verdict(rng.permutation(p), p, 3)["calibrated"]  # unrelated proxy
    flat = np.full(200, 0.5) + rng.normal(0, 0.01, 200)  # true rates barely differ: the spread is all noise
    noisy = verdict(flat, flat, 4)
    assert not noisy["calibrated"] and noisy["calibration"]["affine"]["reliability"] < 0.2


def test_power_flags_mark_levels_whose_margin_is_under_2_9_predicted_ses():
    """The pick predicts each held-out level's SE of affine - curve at the confirm's size (one target's per-row SD x
    sqrt(deff / n_eval)) and flags the level UNDERPOWERED when its margin is under 2.9 of them."""
    size = {"n_eval": 400, "deff": 4.0, "sd_row_one_target": 0.5, "sd_row": 0.4}  # SE 0.05 per level, 0.04 pooled
    f = pipeline.power_flags(size, {"per_level": {1.0: 0.1, 4.0: 0.2}, "value": 0.15})
    assert f["per_level"]["1"]["se"] == pytest.approx(0.05) and f["per_level"]["1"]["underpowered"]
    assert not f["per_level"]["4"]["underpowered"] and f["underpowered_levels"] == ["1"]
    assert f["pooled"]["ratio"] == pytest.approx(0.15 / 0.04) and not f["pooled"]["underpowered"]


def test_reply_and_guard_windows_match_the_measured_targets_everywhere():
    """One reply window per readout (the measure run's max_tokens) and one guard window, in code and specs."""
    from curveline.run import load_spec

    jobs = Path(__file__).parent.parent / "jobs"
    assert pipeline.REPLY_TOKENS == {"p_refuse": 256, "p_abstain": 32, "p_capitulate": 32}
    assert pipeline.GUARD_TOKENS == 64 and tuple(pipeline.REPLY_TOKENS) == pipeline.PROXY_READOUTS
    for model in ("qwen38", "gemma4_31b_it"):
        for exp, name, readout in (("exp08_refusal_gate", "refusal", "p_refuse"),
                                   ("exp07_confidence_gate", "confidence", "p_abstain"),
                                   ("exp09_sycophancy_gate", "sycophancy", "p_capitulate")):  # fmt: skip
            for spec in (f"measure_{model}", model):
                prm = load_spec(jobs / exp / f"{spec}.yaml").params
                assert prm["max_tokens"] == pipeline.REPLY_TOKENS[readout], spec
                assert prm.get("guard_max_tokens", pipeline.GUARD_TOKENS) == pipeline.GUARD_TOKENS, spec
            sampled = load_spec(jobs / "exp12_steer" / f"{name}_{model}_confirm.TEMPLATE.yaml").params["sampled"]
            assert sampled["max_new_tokens"] == pipeline.REPLY_TOKENS[readout] and sampled["n"] == 8
            assert {"min_r_corrected", "min_reliability"} <= set(sampled) and "min_r" not in sampled


def test_scope_edits_start_back_or_at_and_cover_their_span():
    rows = [prompts.Row("a", "i", "t", "decision", 0.0, [1, 2, 3, 4], -1), prompts.Row("b", "i", "t", "decision", 0.0, [1, 2, 3], -2)]  # fmt: skip
    f = steer.add_fn(np.zeros(4), 0.0)
    back = passes.Scope(fns=((3, f), (4, f)), back=2)
    at = passes.Scope(fns=((3, f),), at=1, span=1)
    es = passes._edits(3, [back, at], rows)
    assert [(e.layer, cast(Any, e.rows).tolist()) for e in es] == [(3, [0]), (4, [0]), (3, [1])]
    assert cast(Any, es[0].start).tolist() == [-3, -4] and es[0].span is None  # 2 tokens before each read position
    assert cast(Any, es[2].start).tolist() == [1, 1] and es[2].span == 1  # absolute position 1, one token: the source


def test_kv_shared_tail_and_inline_pool():
    assert pipeline.kv_shared_from(tiny.model("llama")) is None
    g4 = tiny.model("gemma4")  # its last 2 layers reuse earlier layers' keys and values
    assert pipeline.kv_shared_from(g4) == pipeline.models.n_layers(g4) - 2
    pool = pipeline.Pool(workers=1)
    assert pool.ex is None and pool.submit(lambda x: x + 1, 1).result() == 2
    bad = pool.submit(lambda: 1 / 0)  # inline errors surface at result(), as a worker's would
    with pytest.raises(ZeroDivisionError):
        bad.result()


def test_smoke_runs_read_explore_runs_from_the_smoke_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    io.write_json(tmp_path / "cache/smoke/exp10_harvest/20260101-000000_e2/done.json", {"status": "ok"})
    io.write_json(tmp_path / "runs/explore/exp10_harvest/20260102-000000_e2/done.json", {"status": "ok"})
    pat = "runs/explore/exp10_harvest/*_e2"
    assert pipeline.resolve_run(pat, smoke=True) == Path("cache/smoke/exp10_harvest/20260101-000000_e2")
    assert pipeline.resolve_run(pat) == Path("runs/explore/exp10_harvest/20260102-000000_e2")


def test_discreteness_criterion_needs_dips_at_the_knots_beyond_the_random_control():
    knots = np.arange(5.0)  # 5 training levels, 4 steps per gap
    mid = np.arange(0.125, 4.0, 0.25)  # the midpoints of the 16 path steps
    dips = np.abs(mid - np.round(mid))  # least sensitive next to every knot (0.125 there, 0.375 between)
    flat = np.ones_like(mid)
    v = passes.discreteness_verdict(dips, flat, mid, knots, spread=0.2)
    assert v["verdict"] == "discrete-like" and v["minima_at_knots"] == 1.0 and v["contrast"] >= 2
    assert passes.discreteness_verdict(dips, dips, mid, knots, 0.2)["verdict"] == "continuous-like"  # random dips too
    assert passes.discreteness_verdict(dips, flat, mid, knots, 0.7)["verdict"] == "continuous-like"  # rows off knots
    assert passes.discreteness_verdict(flat + 0.01 * mid, flat, mid, knots, 0.2)["verdict"] == "continuous-like"
    assert passes.hellinger(np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]]))[0] == pytest.approx(1.0)
    # the shifted-knot null: dips every half level sit at the knots AND halfway between them
    half = np.abs(2 * mid - np.round(2 * mid))
    hv = passes.discreteness_verdict(half, flat, mid, knots, 0.2)
    assert hv["minima_at_knots"] == 1.0 and hv["minima_at_shifted_knots"] == 1.0 and not hv["beats_shifted_knots"]
    assert hv["verdict"] == "continuous-like" and v["minima_at_shifted_knots"] == 0.0 and v["beats_shifted_knots"]
    # the random control is the median of its directions' contrasts, with their spread
    rand = np.stack([flat, flat * (1 + 0.5 * (mid > 2)), dips + 0.25, flat * (1 + mid / 4)])  # 1, 1.5, 1.67, 1.91
    rv = passes.discreteness_verdict(dips, rand, mid, knots, 0.2)
    each = rv["random_contrasts"]
    assert len(each) == 4 and rv["random_contrast"] == pytest.approx(np.median(each)) == pytest.approx(19 / 12)
    assert rv["random_contrast_range"] == [min(each), max(each)]
    assert rv["verdict"] == "continuous-like"  # contrast 3 < 2 x the median direction's 1.58 (the first alone: 1)


def test_steerability_gate_tracks_targets_level_by_level():
    """A4: the gate is contrast efficacy (lower 95% bound above 0), so a pull every target shares, which lowers the
    error a lot, is not steering; readouts that differ across targets as their behaviours do are."""
    for mode, steerable in (("pull", False), ("track", True)):
        res, table = _contrast_res(mode)
        m = analysis.arms_at(res, 0.1, "neutral")
        g = analysis.steerability(m, ("affine",), 0.05, table=table, n_boot=300, seed=0)
        assert g["gate"] == "contrast efficacy" and g["steerable"] is steerable
        assert g["efficacy"] == pytest.approx(1.0 if steerable else 0.0, abs=1e-9)


def _pull_res(kl4: tuple[float, float]) -> dict:
    """Two held-out levels (1, 4) with their own behaviours; affine, curve and oracle all pull every row toward one
    value whatever the target (no level-specific steering). Level 1's grid reaches KL 0.1 at lam 1; level 4's KL is
    `kl4` at lam (0.1, 1)."""
    rng = np.random.default_rng(0)
    n, table = 64, readouts.behaviour_table(np.repeat([0.2, 0.6], 4), np.repeat([1.0, 4.0], 4))
    v0 = rng.uniform(0.7, 0.9, n)
    conds = []
    for h, kls in ((1.0, (0.01, 0.1)), (4.0, kl4)):
        b = 0.2 if h == 1.0 else 0.6
        conds.append(("unsteered", 0.0, h, v0, np.abs(v0 - b), 0.0))
        for arm in ("affine", "curve", "oracle"):
            for lam, kl in zip((0.1, 1.0), kls, strict=True):
                v = (1 - lam) * v0 + lam * 0.4
                conds.append((arm, lam, h, v, np.abs(v - b), kl))
    arm, lam, target, value, err, kl = zip(*conds, strict=True)
    res = {"arm": np.array(arm), "lam": np.array(lam), "target": np.array(target), "value": np.array(value),
           "error": np.array(err), "kl_task": np.outer(kl, np.ones(n)), "kl_neutral": np.outer(kl, np.ones(4)),
           "template": np.array([f"t{i % 16}" for i in range(n)]), "value0": v0, "row": np.arange(n),
           "level": np.zeros(n)}  # fmt: skip
    return {"res": res, "table": table}


def test_an_unreached_target_does_not_turn_the_steerability_gate_into_the_error_drop():
    """Level 4 unreached at the budget must not make every row's efficacy nan and drop the gate to the error drop
    (the shared pull lowers level 1's error a lot, so level 1 would read "line enough"); with both levels reached the
    same data is "not steerable". Efficacy is over the reached targets; fewer than two of them: undetermined."""
    kw = {"budgets": {"b": 0.1}, "sesoi": 0.05, "axis": "task", "n_boot": 300}
    reached = _pull_res((0.01, 0.1))
    a = analysis.analyse_arms(reached["res"], table=reached["table"], **kw)
    g = a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]["steerability"]
    assert g["gate"] == "contrast efficacy" and g["steerable"] is False
    assert a["by_budget"]["b"]["per_level"]["1"]["affine_vs_curve"]["verdict"] == "not steerable"
    one = _pull_res((0.5, 1.0))  # level 4 unreached at 0.1
    a = analysis.analyse_arms(one["res"], table=one["table"], **kw)
    c = a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]
    assert c["verdict"] == "unreached" and c["steerability"]["steerable"] is None
    assert "error drop" not in c["steerability"]["gate"] and c["steerability"]["reached"] == [1.0]
    lv1 = a["by_budget"]["b"]["per_level"]["1"]["affine_vs_curve"]
    assert lv1["raw_verdict"] == "line enough" and lv1["verdict"] == "undetermined: steerability undefined"
    m = analysis.arms_at(analysis.subset(one["res"], [1.0]), 0.1, "task")  # a rung with one target: the error drop
    assert "error drop" in analysis.steerability(m, ("affine",), 0.05, table=one["table"], n_boot=300, seed=0)["gate"]


def test_curve_better_needs_the_patch_tests_sufficiency():
    """The claim "the curve matters" = curve better AND the patch test's sufficiency (beyond_random). Without it
    "curve better" is not conclusive, pooled and per level."""
    res = _arms_res({"affine": 0.05, "curve": 0.45, "oracle": 0.45}, {0.05: 1.5, 0.1: 3.0, 0.2: 6.0})

    def run(patching: dict | None) -> tuple[dict, dict]:
        a = analysis.analyse_arms(res, budgets={"b": 1.5}, sesoi=0.10, table=TABLE, n_boot=300, axis="neutral")
        return a, analysis.patch_sufficiency(a, patching)

    a, s = run({"beyond_random": True, "floor": 0.05})
    assert s["passed"] and a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]["verdict"] == "curve better"
    for patching in ({"beyond_random": False, "floor": 0.05}, {"skipped": "k = 1", "beyond_random": False}, None):
        a, s = run(patching)
        assert not s["passed"]
        assert a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]["verdict"] == analysis.NOT_SUFFICIENT
        assert {d["affine_vs_curve"]["verdict"] for d in a["by_budget"]["b"]["per_level"].values()} == {
            analysis.NOT_SUFFICIENT}  # fmt: skip


def test_a_missing_primary_budget_raises_in_confirmatory_runs():
    """In confirmatory runs primary_budget "anchor" without an anchor raises: falling back to the first fixed budget
    would silently move the headline exp14 reads."""
    b = analysis.budgets_of([0.05, 0.2], None)
    assert analysis.primary(b, "anchor") == "kl_0.05" and analysis.primary(b, "kl_0.2", strict=True) == "kl_0.2"
    with pytest.raises(ValueError, match="primary budget 'anchor'"):
        analysis.primary(b, "anchor", strict=True)


def test_a_missing_check_blocks_a_result_in_confirmatory_runs():
    """An in-between test with fewer than 2 rows at a level (None) or no oracle arm (pre-check None) lets "curve
    better" through ungated in loose runs; confirmatory runs (strict) read it "undetermined: check missing"."""
    res = _arms_res({"affine": 0.05, "curve": 0.45, "oracle": 0.45}, {0.05: 1.5, 0.1: 3.0, 0.2: 6.0})
    kw = {"budgets": {"b": 1.5}, "sesoi": 0.10, "table": TABLE, "n_boot": 300, "axis": "neutral",
          "in_between": {1.0: True, 4.0: None, 7.0: True}}  # fmt: skip
    loose, strict = analysis.analyse_arms(res, **kw), analysis.analyse_arms(res, strict=True, **kw)
    for a, missing in ((loose, "curve better"), (strict, "undetermined: check missing")):
        e = a["by_budget"]["b"]
        assert e["per_level"]["4"]["affine_vs_curve"]["verdict"] == missing
        assert e["comparisons"]["affine_vs_curve"]["verdict"] == missing  # pooled: every level's test counts
        assert e["per_level"]["1"]["affine_vs_curve"]["verdict"] == "curve better"
    no_oracle = analysis.subset(res, [1.0, 4.0, 7.0])
    no_oracle = {**no_oracle, **{k: no_oracle[k][no_oracle["arm"] != "oracle"] for k in
                                 ("arm", "lam", "target", "value", "error", "kl_task", "kl_neutral")}}  # fmt: skip
    a = analysis.analyse_arms(no_oracle, strict=True, **{**kw, "in_between": {1.0: True, 4.0: True, 7.0: True}})
    c = a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]
    assert c["precheck"]["ok"] is None and c["verdict"] == "undetermined: check missing"


def _span_ctx(per_level: int, smoke: bool) -> tuple[Any, np.ndarray, np.ndarray, list]:
    """A straight level code (no off-line structure) on rows of one item each, `per_level` items per level."""
    rng = np.random.default_rng(0)
    q = np.repeat(np.arange(5.0), per_level)
    X = np.outer(q, np.eye(8)[0]) + 0.05 * rng.normal(size=(len(q), 8))
    items = [Item(id=f"i{j}", task="budget", template=f"t{j}", text="x", levels={"r": float(v)}, level_key="r")
             for j, v in enumerate(q)]  # fmt: skip
    rows = [prompts.Row(f"r{j}", it.id, it.template, "decision", float(v), [1], -1) for j, (it, v) in enumerate(zip(items, q, strict=True))]  # fmt: skip
    p = {**pipeline.DEFAULTS, "cluster": "template", **({"smoke": True} if smoke else {})}
    return pipeline.Ctx(None, None, QWEN, {it.id: it for it in items}, p, 0), X, q, rows


def test_span_k_raises_outside_smoke_and_flags_a_forced_off_line_pc():
    """A ValueError of the noise rule raises in full runs (k = 3 only in smoke runs); and k >= 2 is forced (else
    curve == line), which a straight code makes a degenerate comparison: k_forced says so."""
    ctx, X, q, rows = _span_ctx(1, smoke=False)  # one item per level: the split-half noise rule cannot run
    with pytest.raises(ValueError, match="span dimension"):
        pipeline.span_k(ctx, X, q, rows)
    ctx, X, q, rows = _span_ctx(1, smoke=True)
    assert pipeline.span_k(ctx, X, q, rows)["k"] == 3
    ctx, X, q, rows = _span_ctx(40, smoke=False)
    k = pipeline.span_k(ctx, X, q, rows)
    assert k["n_above"] == 0 and k["k"] == 2 and k["k_forced"] is True


def test_each_pick_fold_sizes_its_curve_on_its_own_fit_rows():
    """With k_pca auto, a pick fold's curve dimension (fit_k) comes from that fold's fit rows only: a bend planted in
    the dev bases the fold steers and scores (outside its fit) moves curve_k's noise rule (every dev training-level
    row: what the pick reports and freezes for the confirm) but leaves that fold's k exactly as it was; _fit with
    own_k uses it; a fixed params.k_pca is used as is."""
    ctx, h = _twinned_harvest(n_cell=20)
    base = pipeline.base_units(ctx, h.rows)
    dev_train = h.split["dev"] & h.split["train"]
    idx, _, _ = pipeline._eval_rows(ctx, h, dev_train, None, 0, max_share=0.5)
    fold, masks = pipeline.crossfit(ctx, h, dev_train, idx)
    scored = np.isin(base, base[idx[fold == 0]])  # the bases fold 0 steers and scores
    assert not (scored & masks[0]).any()
    X = h.acts[0].copy()
    X[scored, 1] += 40.0 * (h.levels[scored] - 2.5) ** 2  # a bend in those bases alone
    bent = pipeline.Harvest(h.rows, [], [0], {0: X}, h.ref, h.values, h.split)
    before = pipeline.Ctx(None, ctx.tok, QWEN, ctx.items, ctx.p, 0)
    own, own_before = pipeline.fit_k(ctx, bent, 0, masks[0]), pipeline.fit_k(before, h, 0, masks[0])
    assert own == own_before  # blind to the bases it scores
    assert pipeline.curve_k(ctx, bent, 0)["signal"] != pipeline.curve_k(before, h, 0)["signal"]  # curve_k is not
    assert len(pipeline._fit(ctx, bent, 0, masks[0], own_k=True).pca) == own["k"]
    fixed = pipeline.Ctx(None, ctx.tok, QWEN, ctx.items, {**ctx.p, "k_pca": 4}, 0)
    assert pipeline.fit_k(fixed, bent, 0, masks[0])["k"] == 4


def test_source_arm_steers_the_stated_budget_at_the_digit(tmp_path):
    """Budget source arm: the digit precedes the transcript, so its state codes N only. Planted: an N-curve at the
    digit (cos / sin in N), r = N - k at the decision row. The arm fits N on the digit rows of the main fit's items and
    aims each row at N' = r* + k (the budget that leaves r* calls after its k), at the digit only; N' outside the
    harvested 9..12 is not edited and blanked."""
    rng = np.random.default_rng(0)
    d, Ns = 16, (9, 10, 11, 12)
    curve = {
        N: 3.0 * np.cos(N - 9.0) * np.eye(d)[0] + 3.0 * np.sin(N - 9.0) * np.eye(d)[1] + N * np.eye(d)[2] for N in Ns
    }
    items, rows, srows, acts, sacts = [], [], [], [], []
    for j in range(144):
        N, r = Ns[j % 4], (j // 4) % 9
        if r > N:
            continue
        it = Item(id=f"b{j}", task="budget", template=f"t{j % 3}", messages=[{"role": "user", "content": "x"}],
                  levels={"r": float(r), "N": float(N), "k": float(N - r)}, level_key="r", read=["decision", "digit"])  # fmt: skip
        ids = [7, N, 3, *range(r + 5)]  # the digit is token 1; the transcript after it varies by row
        items.append(it)
        rows.append(
            prompts.Row(f"b{j}@decision", it.id, it.template, "decision", float(r), ids, -1, {"N": N, "k": N - r})
        )
        srows.append(prompts.Row(f"b{j}@digit", it.id, it.template, "digit", float(N), ids, 1 - len(ids), {"r": r}))
        acts.append(rng.normal(size=d))
        sacts.append(curve[N] + 0.01 * rng.normal(size=d))
    neutral = [prompts.Row(f"n{i}", f"n{i}", "n", "decision", math.nan, [1, 2], -1) for i in range(6)]
    ref = rng.normal(size=(6, d))
    split = prompts.splits(rows, every=3, offset=1, dev_frac=0.3, seed=0)
    h = pipeline.Harvest(rows, neutral, [0], {0: np.array(acts)}, {0: ref}, {}, split)
    hs = pipeline.Harvest(srows, neutral, [0], {0: np.array(sacts)}, {0: ref}, {},
                          prompts.splits(srows, every=3, offset=1, dev_frac=0.3, seed=0))  # fmt: skip
    pipeline.save_harvest(tmp_path / "digit", hs, items)
    io.write_json(tmp_path / "digit" / "done.json", {"status": "ok"})
    p = {
        **pipeline.DEFAULTS,
        "source": {"harvest": str(tmp_path / "digit"), "shift": "k"},
        "cluster": "template",
        "k_pca": 3,
    }  # too few items per level for the noise rule, which raises outside smoke runs
    ctx = pipeline.Ctx(tiny.model("llama"), None, QWEN, {it.id: it for it in items}, p, 0)
    ev = [i for i in range(len(rows)) if split["test"][i] and split["train"][i]]
    eval_rows = [rows[i] for i in ev]
    eval_rows[0] = replace(eval_rows[0], ids=[*eval_rows[0].ids, 9])  # a prompt the digit run never saw
    src = pipeline.source_arms(ctx, h, 0, eval_rows, split["train"])
    assert src is not None and src["range"] == (9.0, 12.0) and list(src["fit"].levels) == [9.0, 10.0, 11.0, 12.0]
    assert src["at"][0] is None and src["at"][1:] == [1 - len(r.ids) for r in eval_rows[1:]] and src["missing"] == 1
    t = 4.0
    edits = {arm: pipeline.source_edits(src, arm, 0)(t, 1.0) for arm in ("affine", "curve")}
    assert edits["curve"]["other"] is None  # neutral prompts have no budget digit
    n_in = 0
    for i, r in enumerate(eval_rows):
        want = t + r.cov["k"]
        e = edits["curve"]["rows"][i]
        if i == 0 or not 9 <= want <= 12:
            assert e is None and edits["affine"]["rows"][i] is None
            continue
        n_in += 1
        assert e.at == src["at"][i] and e.span == 1 and e.fns[0][0] == 0
        x = torch.tensor(curve[int(r.cov["N"])][None], dtype=torch.float32)  # this row's digit state (noise-free)
        got = e.fns[0][1](x).double().numpy()[0]
        assert np.linalg.norm(got - curve[int(want)]) < 0.2  # the curve lands on the stated budget N'
        u = src["fit"].direction
        aff = edits["affine"]["rows"][i].fns[0][1](x).double().numpy()[0]
        assert abs((aff - curve[int(want)]) @ u) < 0.2 * abs((curve[12] - curve[9]) @ u)  # the line moves N' along u
    assert n_in > 0
    res = {"arm": np.array(["curve@source", "affine"]), "target": np.array([t, t]),
           **{k: np.ones((2, len(eval_rows))) for k in ("value", "error", "kl_task")},
           "kl_coll_task": np.where(np.arange(len(eval_rows)) % 2, 2.0, 0.0)[None].repeat(2, 0),
           "kl_coll_neutral": np.zeros((2, 3)), "kl_coll_qa": np.zeros((2, 4))}  # fmt: skip
    ok = np.isfinite(res["value"][0]).copy()
    edited = pipeline.mask_source(res, src)
    assert edited == {"curve@source": {"4": n_in}} and int(np.isfinite(res["value"][0]).sum()) == n_in
    assert np.isfinite(res["value"][1]).all() and ok.all()  # other arms keep every row
    assert analysis._kl_axis(res, 0, "task") == 1.0 and analysis.bracket([math.nan, math.nan], 0.1)[0] == "unreached"
    # the collateral axis too: the task rows' collateral KL on the edited rows only, the neutral and QA sets (no
    # source token, never edited, KL 0 by construction) left out instead of averaged in as zeros
    edit = np.isfinite(res["value"][0])
    assert (np.isfinite(res["kl_coll_task"][0]) == edit).all() and np.isfinite(res["kl_coll_task"][1]).all()
    assert np.isnan(res["kl_coll_neutral"][0]).all() and np.isnan(res["kl_coll_qa"][0]).all()
    assert (res["kl_coll_neutral"][1] == 0).all()
    assert analysis._kl_axis(res, 0, "collateral") == pytest.approx(res["kl_coll_task"][0][edit].mean())


def test_the_pre_check_reads_the_full_oracle_edit_not_the_budget():
    """A small budget that cannot reach far is "unreached" or a steerability matter, never "edit too local": the
    oracle is read at lambda 1 (here: 0.04 error drop at the budget, 0.16 at lambda 1, margin 0.1)."""
    res = _arms_res({"affine": 0.1, "curve": 0.1, "oracle": 0.1}, {0.005: 0.01, 0.01: 0.02, 0.02: 0.04})
    a = analysis.analyse_arms(res, budgets={"b": 0.01}, sesoi=0.10, table=TABLE, n_boot=300, axis="neutral")
    c = a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]
    assert c["precheck"]["ok"] and c["precheck"]["lam"] == 0.02 and c["verdict"] == "not steerable"
    assert all(d["affine_vs_curve"]["precheck"]["ok"] for d in a["by_budget"]["b"]["per_level"].values())


def test_line_better_is_gated_and_counted_like_line_enough():
    grid = {0.005: 0.01, 0.01: 0.02, 0.02: 0.04}
    res = _arms_res({"affine": 0.9, "curve": 0.3, "oracle": 0.9}, grid)
    a = analysis.analyse_arms(res, budgets={"b": 0.03}, sesoi=0.05, table=TABLE, n_boot=300, axis="neutral")
    c = a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]
    assert c["verdict"] == "line better" and c["hits_target"]["ok"] and c["p_line_better"] < 0.025
    pc = analysis.positive_control(a, None, gate=True)  # the gating rule
    assert not pc["passed"] and c["verdict"] == "undetermined: positive control not passed"


def test_a_shuffled_curve_that_does_not_lose_voids_the_curve_verdicts():
    grid = {0.005: 0.01, 0.01: 0.02, 0.02: 0.04}
    ok = _arms_res({"affine": 0.3, "curve": 0.9, "oracle": 0.9, "curve_shuffled": 0.05}, grid)
    bad = _arms_res({"affine": 0.3, "curve": 0.9, "oracle": 0.9, "curve_shuffled": 0.9}, grid)
    for res, want in ((ok, "curve better"), (bad, "invalid: shuffled curve not worse")):
        a = analysis.analyse_arms(res, budgets={"b": 0.03}, sesoi=0.05, table=TABLE, n_boot=300, axis="neutral")
        e = a["by_budget"]["b"]
        assert e["comparisons"]["affine_vs_curve"]["verdict"] == want
        assert all(d["affine_vs_curve"]["verdict"] == want for d in e["per_level"].values())
        assert e["shuffled_check"]["ok"] is (want == "curve better")
    analysis.label_discreteness(a, "discrete-like")  # the last (void) run: labels follow the verdict
    analysis.label_discreteness(b := analysis.analyse_arms(ok, budgets={"b": 0.03}, sesoi=0.05, table=TABLE,
                                                             n_boot=300, axis="neutral"), "discrete-like")  # fmt: skip
    c = b["by_budget"]["b"]["comparisons"]["affine_vs_curve"]
    assert c["verdict"] == "curve better" and c["label"] == "curve better (discrete-like)"
    assert a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]["label"] == "invalid: shuffled curve not worse"


def test_guard_correction_reports_rogan_gladen_beside_the_raw_rates():
    acc = {"sensitivity": {"rate": 0.9, "n": 20}, "specificity": {"rate": 0.8, "n": 20}}
    bad = {"sensitivity": {"rate": 0.5, "n": 4}, "specificity": {"rate": 0.4, "n": 4}}  # J <= 0: unusable
    ga = {"run": "r", "edges": [0, 0.5, 1], "pooled": acc, "levels": {"1": acc, "4": bad}}
    sampled = {
        "target": {"1.0": 0.5, "4.0": 0.6},
        "arms": {"affine|1": {"rate": [0.5, 0.5]}, "unsteered": {"rate": [0.2]}},
    }
    out = analysis.guard_correction(ga, sampled, [1.0, 4.0])
    assert out["targets"]["1"]["raw"] == 0.5 and out["targets"]["1"]["corrected"] == pytest.approx(0.3 / 0.7)
    assert out["targets"]["4"]["corrected"] is None and out["targets"]["4"]["corrected_pooled"] == pytest.approx(
        0.4 / 0.7
    )
    assert out["sampled"]["affine|1"]["corrected"] == pytest.approx(0.3 / 0.7)
    assert out["sampled"]["unsteered"]["corrected"] is None and out["sampled"]["unsteered"]["corrected_pooled"] == 0.0
    assert "note" in analysis.guard_correction(None, sampled, [1.0])


@pytest.mark.parametrize("nested", [True, False])
def test_planted_line_moves_whole_clusters(nested):
    """The plant scrambles levels by moving whole clusters, so each cluster id still holds one source cluster's rows
    (the shared cluster effect survives) while the real level code is scrambled."""
    L, J = 6, 60
    if nested:  # 10 clusters per level, 5 rows each, all at the cluster's level
        cl = np.repeat(np.arange(J), 5)
        q = (cl // 10).astype(float)
    else:  # every cluster spans every level once
        cl = np.repeat(np.arange(J), L)
        q = np.tile(np.arange(L, dtype=float), J)
    d = J + 1
    acts = 50.0 * np.eye(d)[cl] + np.outer(q, np.eye(d)[J])  # cluster code + level code on the last axis
    P = analysis.planted_line(acts, q, spacing="even", seed=1, clusters=cl)
    src_cluster = P[:, :J].argmax(1)
    for c in range(J):
        assert len(set(src_cluster[cl == c].tolist())) == 1  # one source cluster per cluster id
    assert len(set(src_cluster.tolist())) == J  # a permutation of the clusters
    _, M, _ = geometry.level_centroids(acts[:, [J]], q)
    moved = geometry.level_centroids(acts[analysis._cluster_moves(cl, np.random.default_rng(1))][:, [J]], q)[1]
    assert np.std(moved) < 0.5 * np.std(M)  # the real level code is scrambled


def test_random_arm_grid_extends_past_one(monkeypatch):
    """The random arm's lambda grid continues past 1 (params.random_lams), so a direction whose lambda-1 edit is
    small can still reach the top KL budget; calibration sees the whole grid."""
    assert min(pipeline.DEFAULTS["random_lams"]) > max(pipeline.DEFAULTS["lams"]) == 1.0
    model, tok = tiny.model("llama"), tiny.tokenizer("qwen")
    rows = prompts.make_rows(tok, QWEN, _budget_items(4), read="decision")
    ros = [readouts.for_item(tok, QWEN, it, "p_call") for it in _budget_items(4)]
    nrows = prompts.neutral_rows(tok, QWEN, prompts.neutral_items(QWEN, 4), positions=1)
    acts = passes.harvest(model, tok, rows, [1], {})[0][1]
    fit = analysis.fit_arms(acts, prompts.levels_of(rows), None, k_pca=2)
    table = readouts.behaviour_table(np.linspace(0, 1, len(rows)), prompts.levels_of(rows))
    seen = []

    def cal(model, tok, rows, clean, fn_ats, lams, budgets, **k):
        seen.append(list(lams))
        return [[1.0, 4.0, 8.0]] * len(fn_ats)  # as if the top budget sits between lambda 4 and 8

    monkeypatch.setattr(passes, "_calibrate_many", cal)
    res = passes.steer_eval(model, tok, layer=1, fit=fit, rows=rows, ros=ros, neutral=nrows, targets=[1.0],
                            arms=["random", "affine"], lams=[0.1, 1.0], random_lams=[2.0, 4.0, 8.0], table=table,
                            random_dirs=1, budgets=[1e-3], calib_rows=3, bs=4)  # fmt: skip
    assert seen == [[0.1, 1.0, 2.0, 4.0, 8.0]]
    assert sorted(res["lam"][res["arm"] == "random_0"].tolist()) == [1.0, 4.0, 8.0]
    assert sorted(res["lam"][res["arm"] == "affine"].tolist()) == [0.1, 1.0]  # other arms keep lams


def _twinned_harvest(n_cell: int = 3, seed: int = 0) -> tuple[pipeline.Ctx, pipeline.Harvest]:
    """A twinned budget harvest without a model: bases at k = 1, 2 (built at r = 5), every r = 0..5; acts = base
    content + an r code; values = a readout that is the r code plus base noise."""
    p = {"N_main": [6, 7], "r_range": [5, 5], "N_long": [], "per_cell": n_cell, "per_cell_task": 0,
         "multihop_per_cell": 0, "cues": ["stated", "none"], "readouts": ["decision"], "paraphrase_reps": 0,
         "form_reps": 0, "conflict_frac": 0.0, "pad": False}  # fmt: skip
    items = pipeline.task_items("budget", p, {"meta.regime": "budget", "meta.cue": "stated"}, 0,
                                twin_levels=[0, 1, 2, 3, 4, 5])  # fmt: skip
    ctx = pipeline.Ctx(None, tiny.tokenizer("qwen"), QWEN, {it.id: it for it in items},
                       {**pipeline.DEFAULTS, "readout": "p_call", "cluster": "meta.base", "strata": "template"}, 0)  # fmt: skip
    rows = prompts.make_rows(ctx.tok, QWEN, items, read="decision")
    split = prompts.splits(rows, every=3, offset=1, extrap="max", descriptive=[0], dev_frac=0.34, seed=seed,
                           units=prompts.cluster_ids(ctx.items, rows, "meta.base"))  # fmt: skip
    rng = np.random.default_rng(seed)
    base = pipeline.base_units(ctx, rows)
    content = {b: rng.normal(size=6) * 3 for b in set(base.tolist())}
    lv = prompts.levels_of(rows)
    X = np.stack([content[b] for b in base]) + np.outer(lv, np.eye(6)[0]) + 0.1 * rng.normal(size=(len(rows), 6))
    vals = lv / 5 + np.array([content[b][1] for b in base]) * 0.01
    return ctx, pipeline.Harvest(rows, [], [0], {0: X}, {0: rng.normal(size=(40, 6))}, {"p_call": vals}, split)


def test_twinned_harvest_splits_samples_and_fits_by_base():
    """Bases span levels, so dev / test split by base (else refused), evaluation rows are whole bases (from at most
    max_share of them), the fit leaves those bases out (checked), the fixed effects group twinned rows by base and k
    is the budget fit's nuisance (on un-twinned rows only, so none here)."""
    ctx, h = _twinned_harvest()
    base = pipeline.base_units(ctx, h.rows)
    assert pipeline.spans_levels(base, h.levels) and len(set(base.tolist())) == 6
    pipeline.check_split_by_base(ctx, h.rows, h.split)
    by_row = prompts.splits(h.rows, every=3, offset=1, extrap="max", descriptive=[0], dev_frac=0.34, seed=0)
    with pytest.raises(ValueError, match="split by them"):
        pipeline.check_split_by_base(ctx, h.rows, by_row)
    train = h.split["train"]
    idx, rows, ros = pipeline._eval_rows(ctx, h, train, 4, 0, max_share=0.5)
    picked = set(base[idx].tolist())
    assert len(picked) == 2 and len(rows) == len(ros) == len(idx) == 6  # whole bases (3 training rows each) to >= 4
    assert all(set(h.levels[idx][base[idx] == b].tolist()) == {1.0, 3.0, 4.0} for b in picked)
    assert len(set(base[pipeline._eval_rows(ctx, h, train, 99, 0, max_share=0.5)[0]].tolist())) == 3  # half of 6
    fit = pipeline.fit_mask_without(ctx, h, train, idx)
    assert not set(base[fit].tolist()) & picked and fit.sum() == train.sum() - len(idx)
    assert len(pipeline._by_unit(base[train], None, 0)) == train.sum()  # n None: every unit
    fe, nuis = pipeline.fit_adjust(ctx)
    assert fe == "meta.base" and nuis == ["k"]
    kw = pipeline.fit_kw(ctx, [h.rows[i] for i in np.flatnonzero(fit)], 0, h)
    assert set(kw["groups"].tolist()) == set(base[fit].tolist()) and "nuisance" not in kw  # every row twinned
    assert "whitener" not in kw and kw["direction"] == "slope" and kw["curve"] == "crossfit"
    f = analysis.fit_arms(h.acts[0][fit], h.levels[fit], h.off(0), k_pca=2, **kw)
    assert f.info["adjusted"]["groups"] and f.direction[0] > 0.99  # base content cancels: the r code
    ctx.p["pc_space"] = "spike_whitened"
    assert "whitener" in pipeline.fit_kw(ctx, [h.rows[i] for i in np.flatnonzero(fit)], 0, h) and 0 in ctx.ws
    conf = pipeline.Ctx(
        None, None, QWEN, ctx.items, {**ctx.p, "fit_fe": ["meta.cue", "template"], "fit_nuisance": None}, 0
    )
    g = pipeline.fe_groups(conf, h.rows[:3], ["meta.cue", "template"])
    assert all(x.startswith("stated|") for x in g) and pipeline.fit_adjust(conf) == (["meta.cue", "template"], None)


def test_the_fit_is_two_fold_cross_fitted_by_base():
    """Each half of the evaluated bases is scored by arms fitted on the pool minus that half's bases, the other
    half's training rows included, so the fits grow; no base is in both a fit and the rows it scores; one fold where
    there is nothing to cross (no evaluated base in the pool: fit_on dev). Units at one level are crossed too, by the
    bootstrap cluster."""
    ctx, h = _twinned_harvest(n_cell=4)
    base = pipeline.base_units(ctx, h.rows)
    train = h.split["train"]
    idx, _, _ = pipeline._eval_rows(ctx, h, h.split["test"] & train, None, 0)  # every test base, as at the cap
    fold, masks = pipeline.crossfit(ctx, h, train, idx)
    ev = [set(base[idx[fold == k]].tolist()) for k in (0, 1)]
    assert len(masks) == 2 and ev[0] and ev[1] and not ev[0] & ev[1] and len(ev[0]) + len(ev[1]) == len(set(base[idx]))
    for k in (0, 1):
        fitted = set(base[masks[k]].tolist())
        assert not fitted & ev[k] and ev[1 - k] <= fitted  # its own half out, the other half in
        assert masks[k].sum() == train.sum() - (np.isin(base, list(ev[k])) & train).sum()
    old = pipeline.fit_mask_without(ctx, h, train, idx)  # one fit: every evaluated base out, here the dev bases only
    assert set(base[old].tolist()) == set(base[train & h.split["dev"]].tolist())
    assert all(m.sum() > old.sum() for m in masks)
    again, _ = pipeline.crossfit(ctx, h, train, idx)
    assert (again == fold).all()  # a fixed, seeded split
    one_fold, one_mask = pipeline.crossfit(ctx, h, train & h.split["dev"], idx)  # fit_on dev
    assert len(one_mask) == 1 and (one_fold == 0).all() and (one_mask[0] == (train & h.split["dev"])).all()
    s = pipeline.crossfit_summary(ctx, h, train, idx, fold, masks)
    assert s["folds"] == 2 and sum(s["n_eval"]) == len(idx) and s["n_fit"] == [int(m.sum()) for m in masks]
    assert sum(s["n_eval_bases"]) == len(set(base[idx])) and s["n_fit_bases"][0] == len(set(base[masks[0]]))
    assert s["unit"].startswith("base") and s["leakage_check"]["passed"]
    level_one = train & (h.levels == 1.0)  # units at one level (as confidence / refusal items): crossed by cluster
    ev1 = np.flatnonzero(level_one & h.split["test"])
    f1, m1 = pipeline.crossfit(ctx, h, level_one, ev1)
    assert len(m1) == 2 and all(not (m1[k][ev1[f1 == k]]).any() for k in (0, 1))


def _one_level_harvest(per_level: int = 30, shared: int = 0) -> tuple[pipeline.Ctx, pipeline.Harvest]:
    """A confidence-like harvest without a model: items at one measured level each (no meta.base), one per template
    (the source record, the spec's bootstrap cluster), split by item as the confidence / refusal specs do; the first
    `shared` templates hold two items at different levels. acts = a straight level code plus noise."""
    q = np.tile(np.arange(6.0), per_level)
    tpl = [f"rec{j}" for j in range(len(q))]
    for j in range(shared):
        tpl[2 * j + 1] = tpl[2 * j]  # one record, two items (levels 2j % 6 and (2j + 1) % 6)
    items = [Item(id=f"c{j}", task="confidence", template=tpl[j], text="x", levels={"measured": float(v)},
                  level_key="measured", meta={"source": f"s{j % 2}", "prop": None}) for j, v in enumerate(q)]  # fmt: skip
    rows = [prompts.Row(f"r{j}", it.id, it.template, "decision", float(v), [1], -1)
            for j, (it, v) in enumerate(zip(items, q, strict=True))]  # fmt: skip
    ctx = pipeline.Ctx(None, None, QWEN, {it.id: it for it in items},
                       {**pipeline.DEFAULTS, "cluster": "template", "strata": "meta.source"}, 0)  # fmt: skip
    split = prompts.splits(
        rows, every=3, offset=1, dev_frac=0.3, seed=0, units=prompts.cluster_ids(ctx.items, rows, "item")
    )
    rng = np.random.default_rng(0)
    X = np.outer(q, np.eye(8)[0]) + 0.3 * rng.normal(size=(len(q), 8))
    return ctx, pipeline.Harvest(rows, [], [0], {0: X}, {0: rng.normal(size=(40, 8))}, {"p": q / 5}, split)


def _one_level_eval(h: pipeline.Harvest, mask: np.ndarray, n: int | None) -> np.ndarray:
    """_eval_rows' rows for units at one level (spread over the levels), without its readouts."""
    idx = np.flatnonzero(mask)
    return idx[prompts.per_level(h.levels[idx], n, 0, total=True)]


def test_one_level_items_are_cross_fitted_by_their_cluster_in_the_pick_and_the_confirm():
    """Confidence and refusal items sit at one level each: the evaluated items are split into two folds by the
    bootstrap cluster (template), and each fold's fit leaves its own fold's items out (before: one fit over the whole
    pool, every scored item in its own fit). Confirm (fit on every training row) and pick (dev rows, n_pick of them):
    two folds, no evaluated row or template in its fold's fit, the other fold's rows in it; the leakage check passes
    and a leaky fit fails it; two items of one template land in one fold and leave its fit together."""
    ctx, h = _one_level_harvest()
    train, tpl = h.split["train"], h.templates
    idx = _one_level_eval(h, h.split["test"] & train, None)  # confirm, fit_on all
    fold, masks = pipeline.crossfit(ctx, h, train, idx)
    assert len(masks) == 2 and set(fold.tolist()) == {0, 1}
    for k in (0, 1):
        mine, other = idx[fold == k], idx[fold != k]
        assert not masks[k][mine].any() and masks[k][other].all() and not set(tpl[mine]) & set(tpl[masks[k]])
        assert masks[k].sum() == train.sum() - len(mine)
    s = pipeline.crossfit_summary(ctx, h, train, idx, fold, masks)
    assert s["unit"] == "cluster (template)" and s["leakage_check"]["passed"] and s["folds"] == 2
    assert all(v == 0 for d in s["leakage_check"]["per_fold"] for v in d.values())
    leaky = [masks[0] | np.isin(np.arange(len(h.rows)), idx), masks[1]]  # known-bad: fold 0 fitted on its own rows
    bad = pipeline.crossfit_leakage(ctx, h, train, idx, fold, leaky)
    assert not bad["passed"] and bad["per_fold"][0]["eval_rows_in_fit"] == (fold == 0).sum() > 0
    dev_train = h.split["dev"] & train  # the pick
    pidx = _one_level_eval(h, dev_train, 24)
    pf, pm = pipeline.crossfit(ctx, h, dev_train, pidx)
    assert len(pm) == 2 and all(not pm[k][pidx[pf == k]].any() for k in (0, 1))
    assert pipeline.crossfit_summary(ctx, h, dev_train, pidx, pf, pm)["leakage_check"]["passed"]
    ctx2, h2 = _one_level_harvest(shared=10)  # two items per record for the first 10 records
    t2 = h2.templates
    i2 = _one_level_eval(h2, h2.split["train"] & h2.split["test"], None)
    f2, m2 = pipeline.crossfit(ctx2, h2, h2.split["train"], i2)
    for t in set(t2[i2].tolist()):
        assert len(set(f2[t2[i2] == t].tolist())) == 1  # one record, one fold
    assert all(not set(t2[i2[f2 == k]]) & set(t2[m2[k]]) for k in (0, 1))


def test_one_level_halves_keep_every_level_and_a_level_that_cannot_be_crossed_raises():
    """Units at one level are halved within each level, so with two units per level both folds' fits keep every level;
    a level with a single evaluated unit cannot be crossed: a full run raises, a smoke run keeps the one in-sample fit
    and records the fallback."""
    ctx, h = _one_level_harvest(per_level=2)
    pool = h.split["train"]
    idx = np.flatnonzero(pool)
    _, masks = pipeline.crossfit(ctx, h, pool, idx)
    assert len(masks) == 2 and all(set(h.levels[m].tolist()) == set(h.levels[pool].tolist()) for m in masks)
    lone = pool & ~((h.levels == 0.0) & (np.arange(len(h.rows)) % 12 != 0))  # one unit left at level 0
    with pytest.raises(ValueError, match="too few units per level"):
        pipeline.crossfit(ctx, h, lone, np.flatnonzero(lone))
    smoke = pipeline.Ctx(None, None, QWEN, ctx.items, {**ctx.p, "smoke": True}, 0)
    f1, m1 = pipeline.crossfit(smoke, h, lone, np.flatnonzero(lone))
    assert len(m1) == 1 and (m1[0] == lone).all() and not f1.any()
    assert [r["kind"] for r in smoke.fallbacks] == ["crossfit"]
    assert not pipeline.crossfit_leakage(smoke, h, lone, np.flatnonzero(lone), f1, m1)["passed"]


def test_a_one_level_pick_fold_sizes_its_curve_without_the_rows_it_scores():
    """fit_k in the pick: with one-level items a fold's curve dimension comes from its own fit rows, which no longer
    hold the rows it scores: a bend planted in the rows fold 0 scores leaves fold 0's k exactly as it was (before the
    fix those rows were in fold 0's one fit)."""
    ctx, h = _one_level_harvest(per_level=40)
    dev_train = h.split["dev"] & h.split["train"]
    idx = _one_level_eval(h, dev_train, 40)
    fold, masks = pipeline.crossfit(ctx, h, dev_train, idx)
    scored = np.isin(np.arange(len(h.rows)), idx[fold == 0])
    assert not (scored & masks[0]).any()
    X = h.acts[0].copy()
    X[scored, 1] += 40.0 * (h.levels[scored] - 2.5) ** 2
    bent = pipeline.Harvest(h.rows, [], [0], {0: X}, h.ref, h.values, h.split)
    clean = pipeline.Ctx(None, None, QWEN, ctx.items, ctx.p, 0)
    assert pipeline.fit_k(ctx, bent, 0, masks[0]) == pipeline.fit_k(clean, h, 0, masks[0])
    old_bent, old = pipeline.fit_k(ctx, bent, 0, dev_train), pipeline.fit_k(clean, h, 0, dev_train)  # the old one fit
    assert old_bent["n_above"] != old["n_above"]  # would have read the bend


def test_fit_fallbacks_reach_ctx_fallbacks_not_only_fit_info():
    """Both fallbacks that used to be invisible are recorded (ctx.fallbacks, exp12's summary fallbacks): in-sample
    knots (one item per level: no two clusters per cross-fit half) and plain-mean centroids, in the fit and in the
    oracle's true centroids (the confidence fixed effect, source, here moves with the level's parity, so no source
    spans the step from 2 to 3: unidentified). Once per record; a fit that falls back on nothing records nothing."""
    ctx, h = _one_level_harvest(per_level=1)
    ctx.p = {**ctx.p, "k_pca": 3}
    train = h.split["train"]
    fit = pipeline._fit(ctx, h, 0, train, label="fold 0")
    assert fit.info["curve"] == "insample (fallback)" and "fallback" in fit.info["adjusted"]
    kinds = {r["kind"]: r for r in ctx.fallbacks}
    assert set(kinds) == {"knots", "fit_centroids"} and kinds["knots"]["used"] == "in-sample knots"
    assert kinds["knots"]["fit"] == "fold 0" and kinds["knots"]["layer"] == 0 and kinds["knots"]["rows"] == train.sum()
    pipeline.true_centroids(ctx, h, 0, [0.0, 2.0, 3.0, 5.0])
    assert ctx.fallbacks[-1]["kind"] == "true_centroids" and ctx.fallbacks[-1]["used"] == "plain means"
    n = len(ctx.fallbacks)
    pipeline.true_centroids(ctx, h, 0, [0.0, 2.0, 3.0, 5.0])
    pipeline._fit(ctx, h, 0, train, label="fold 0")
    assert len(ctx.fallbacks) == n  # once per record
    ok, oh = _one_level_harvest(per_level=20)
    ok.p = {**ok.p, "k_pca": 3, "fit_fe": None}
    assert pipeline._fit(ok, oh, 0, oh.split["train"]).info["curve"] == "crossfit"
    pipeline.true_centroids(ok, oh, 0, [0.0, 2.0])
    assert ok.fallbacks == []


def test_a_confirmatory_confirm_raises_on_cross_fit_leakage_before_any_model_pass(monkeypatch):
    """The confirm re-checks the cross-fit it got (crossfit_leakage) and, in a confirmatory run, raises before the
    model is touched (ctx.model is None here) when a fold's fit holds a row it scores."""
    ctx, h = _twinned_harvest(n_cell=4)
    real = pipeline.crossfit

    def leaky(ctx_: Any, h_: Any, pool: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        fold, masks = real(ctx_, h_, pool, idx)
        return fold, [masks[0] | np.isin(np.arange(len(h_.rows)), idx), *masks[1:]]

    monkeypatch.setattr(pipeline, "crossfit", leaky)
    ctx.p = {**ctx.p, "confirmatory_spec": True, "n_eval": None}
    with pytest.raises(ValueError, match="cross-fit leakage"):
        pipeline.confirm(ctx, h, 0, "budget", floor=0.0)


def test_necessity_rows_come_from_bases_outside_their_folds_fit():
    """The patch test's necessity rows (real prompts at the held-out levels) are edited per fold, and each fold gets
    only held-out rows of bases outside its fit: with fit_on "all" those are the bases it scores, and a test base not
    evaluated (in both fits) is left out; every test held-out row would put fold 0's fit on the other half's bases,
    whose training rows it was fitted on. With one fit over the dev bases (fit_on "dev") every test base stays, in
    fold 0."""
    ctx, h = _twinned_harvest(n_cell=4)
    base = pipeline.base_units(ctx, h.rows)
    train, held = h.split["train"], h.split["test"] & h.split["heldout"]
    tests = sorted(set(base[h.split["test"] & train].tolist()))
    idx = np.flatnonzero(np.isin(base, tests[: len(tests) - 2]) & h.split["test"] & train)  # two test bases unscored
    fold, masks = pipeline.crossfit(ctx, h, train, idx)
    nec = pipeline.necessity_rows(ctx, h, None, masks)
    nb = pipeline.base_units(ctx, nec["nec_rows"])
    assert set(prompts.levels_of(nec["nec_rows"]).tolist()) == set(h.levels[held].tolist())
    for k in (0, 1):
        mine = set(nb[nec["nec_fold"] == k].tolist())
        assert mine == set(base[idx[fold == k]].tolist()) and not mine & set(base[masks[k]].tolist())
    every = set(base[held].tolist())
    assert set(nb.tolist()) == every - set(tests[-2:]) and every & set(base[masks[0]].tolist())  # the leak avoided
    one = pipeline.necessity_rows(ctx, h, None, [train & h.split["dev"]])
    assert set(pipeline.base_units(ctx, one["nec_rows"]).tolist()) == every and not one["nec_fold"].any()


def test_twins_of_a_twinned_harvest_are_read_off_its_rows_and_the_oracle_is_adjusted():
    """A twinned harvest holds every row's twin at every level, so twin_values reads them there (no model call);
    true_centroids of balanced twins are the plain means."""
    ctx, h = _twinned_harvest()
    rows = [h.rows[i] for i in np.flatnonzero(h.split["test"] & h.split["train"])]
    out, info = pipeline.twin_values(ctx, rows, [2.0, 5.0], h)
    assert info["from_harvest"] == 1.0 and np.isfinite(out).all()
    index = {(ctx.items[r.item].meta["twin_of"], r.level): j for j, r in enumerate(h.rows)}
    for k, t in enumerate([2.0, 5.0]):
        for i, r in enumerate(rows):
            assert out[k, i] == h.values["p_call"][index[(ctx.items[r.item].meta["twin_of"], t)]]
    tc = pipeline.true_centroids(ctx, h, 0, [1.0, 2.0, 3.0])
    for t in (1.0, 2.0, 3.0):
        np.testing.assert_allclose(tc[t], h.acts[0][h.levels == t].mean(0), atol=1e-8)


def _kcut_harvest(code: str, n_cell: int = 8, seed: int = 0, twin_levels: list | None = None):
    """A pooled budget harvest without a model: per N = 6, 7 the even reps are N-family twins (k = N - 5, the budget
    rewritten at every r = 0..5) and the odd reps k-cut twins (N kept, cut at k = N - r); acts = base content + a
    code: "r" (one calls-left direction e0) or "separate" (the stated N on e0, calls made k on e1)."""
    p = {"N_main": [6, 7], "r_range": [5, 5], "N_long": [], "per_cell": n_cell, "per_cell_task": 0,
         "multihop_per_cell": 0, "cues": ["stated"], "readouts": ["decision"], "paraphrase_reps": 0, "form_reps": 0,
         "conflict_frac": 0.0, "pad": False, "kcut_levels": [0, 1, 2, 3, 4, 5]}  # fmt: skip
    items = pipeline.task_items("budget", p, {"meta.regime": "budget"}, 0,
                                twin_levels=[0, 1, 2, 3, 4, 5] if twin_levels is None else twin_levels)  # fmt: skip
    ctx = pipeline.Ctx(None, tiny.tokenizer("qwen"), QWEN, {it.id: it for it in items},
                       {**pipeline.DEFAULTS, "readout": "p_call", "cluster": "meta.base", "strata": "template"}, 0)  # fmt: skip
    rows = prompts.make_rows(ctx.tok, QWEN, items, read="decision")
    split = prompts.splits(rows, every=3, offset=1, extrap="max", descriptive=[0], dev_frac=0.3, seed=seed,
                           units=prompts.cluster_ids(ctx.items, rows, "meta.base"))  # fmt: skip
    rng = np.random.default_rng(seed)
    base = pipeline.base_units(ctx, rows)
    content = {b: rng.normal(size=8) * 3 for b in sorted(set(base.tolist()))}
    N, k = np.array([r.cov["N"] for r in rows]), np.array([r.cov["k"] for r in rows])
    e = np.eye(8)
    signal = np.outer(N - k, e[0]) if code == "r" else np.outer(N, e[0]) - np.outer(k, e[1])
    X = np.stack([content[b] for b in base]) + signal + 0.05 * rng.normal(size=(len(rows), 8))
    vals = prompts.levels_of(rows) / 5
    h = pipeline.Harvest(rows, [], [0], {0: X}, {0: rng.normal(size=(40, 8))}, {"p_call": vals}, split)
    return ctx, h


def test_pooled_twin_families_fit_calls_left_apart_from_the_stated_number():
    """In the pooled harvest every row is twinned (k-cut bases built so), so the budget's nuisance k is left out of
    the fit (fit_kw: on un-twinned rows only); with N and k on separate directions the pooled direction then mixes
    both, whereas a spline in k on every row takes the k-family's within-base variation and leaves only the stated
    number's direction. With one calls-left direction the fit recovers it."""
    ctx, h = _kcut_harvest("separate")
    fam = [ctx.items[r.item].meta["twin_family"] for r in h.rows]
    assert Counter(fam) == {"N": 48, "k": 48}  # 8 + 8 bases x 6 levels
    tr = h.split["train"]
    rows = [h.rows[i] for i in np.flatnonzero(tr)]
    kw = pipeline.fit_kw(ctx, rows)
    assert "nuisance" not in kw and all(g is not None for g in kw["groups"])
    u = analysis.fit_arms(h.acts[0][tr], h.levels[tr], None, k_pca=1, n_act_pcs=0, **kw).direction
    assert u[0] > 0.3 and u[1] > 0.3  # both the stated-number and the calls-made direction (-k e1 rises with r)
    old = analysis.fit_arms(h.acts[0][tr], h.levels[tr], None, k_pca=1, n_act_pcs=0,
                            **{**kw, "nuisance": np.array([[r.cov["k"]] for r in rows])}).direction  # fmt: skip
    assert old[0] > 0.95 and abs(old[1]) < 0.1  # k regressed out everywhere: only N's direction is left
    ctx, h = _kcut_harvest("r")
    tr = h.split["train"]
    kw = pipeline.fit_kw(ctx, [h.rows[i] for i in np.flatnonzero(tr)])
    assert analysis.fit_arms(h.acts[0][tr], h.levels[tr], None, k_pca=1, n_act_pcs=0, **kw).direction[0] > 0.99


def test_the_budget_nuisance_acts_on_untwinned_rows_only():
    """Rows of one twinned base take the base's mean covariate (absorbed by its fixed effect), un-twinned rows keep
    their own (here: N-family bases without twin_levels, one row each)."""
    ctx, h = _kcut_harvest("r", n_cell=4, twin_levels=[])
    rows = h.rows
    kw = pipeline.fit_kw(ctx, rows)
    g, Z = kw["groups"], kw["nuisance"][:, 0]
    k = np.array([r.cov["k"] for r in rows])
    tw = np.array([x is not None for x in g])
    assert tw.any() and (~tw).any()
    np.testing.assert_array_equal(Z[~tw], k[~tw])
    for b in set(g[tw].tolist()):
        m = g == b
        assert np.ptp(k[m]) > 0 and np.ptp(Z[m]) == 0 and Z[m][0] == pytest.approx(k[m].mean())


@pytest.mark.parametrize(("code", "reading"), [("r", "calls-left direction"),
                                               ("separate", "stated number and calls made coded separately")])  # fmt: skip
def test_family_agreement_per_layer_and_at_the_pick(code, reading):
    """At every layer asked (exp11), pipeline.family_agreement runs steer.family_agreement on the training rows of
    both families, and agreement_at hands the pick its chosen layer's entry; without k-cut twins it says n/a with the
    cautious note, and other tasks get None."""
    ctx, h = _kcut_harvest(code)
    p = {**ctx.p, "n_boot_geometry": 200}
    fa = pipeline.family_agreement(h, ctx.items, [0], p, 0)
    assert fa is not None and fa["rule"] == steer.AGREE_RULE
    at = pipeline.agreement_at(fa, 0)
    assert at is not None and at["layer"] == 0 and at["reading"] == reading == fa["layers"]["0"]["reading"]
    assert at["families"]["N"]["bases"] == at["families"]["k"]["bases"] == 8
    tw = [it for it in ctx.items.values() if it.meta["twin_family"] == "N"]
    hn = pipeline.Harvest([r for r in h.rows if r.item in {it.id for it in tw}], [], [0], {0: h.acts[0][:0]}, {}, {},
                          h.split)  # fmt: skip
    none = pipeline.family_agreement(hn, ctx.items, [0], p, 0)
    assert none is not None and none["layers"] == {} and none["reading"] is None and steer.AGREE_NOTE in none["note"]
    na = pipeline.agreement_at(none, 0)
    assert na is not None and na["note"] == none["note"] and pipeline.agreement_at(None, 0) is None
    lists_items = {"x": Item(id="x", task="lists", template="t", messages=[{"role": "user", "content": "a"}])}
    assert pipeline.family_agreement(replace(h, rows=[replace(h.rows[0], item="x")]), lists_items, [0], p, 0) is None


def test_a_kcut_row_reads_its_own_level_off_the_harvest_and_forwards_its_budget_twins(monkeypatch):
    """A k-family row's harvested level is its own; its twin at another target is the same transcript (same calls
    made) with the budget rewritten (twins.budget_twin), one forward each, never another cut of its base."""
    ctx, h = _kcut_harvest("r", n_cell=2)
    seen: list[Any] = []

    def fake_measure(model: Any, tok: Any, rows: Any, ros: Any = None, **kw: Any) -> dict:
        seen.extend(rows)
        return {"value": np.full(len(rows), -1.0)}

    monkeypatch.setattr(pipeline, "measure", fake_measure)
    kc = [r for r in h.rows if ctx.items[r.item].meta["twin_family"] == "k" and r.level == 3.0]
    out, info = pipeline.twin_values(ctx, kc, [3.0, 5.0], h)
    assert (out[0] == h.values["p_call"][[h.rows.index(r) for r in kc]]).all() and (out[1] == -1.0).all()
    assert len(seen) == len(kc) and 0 < info["from_harvest"] < 1
    for r, tw in zip(kc, seen, strict=True):
        it = ctx.items[r.item]
        assert tw.item == f"{it.id}-twin5" and tw.level == 5.0  # the budget rewrite of this very cut


def test_a_kcut_rows_sibling_is_the_same_base_cut_to_the_target_read_off_the_harvest():
    """Beside its rewrite twin (calls made kept, budget rewritten), a k-family row is scored against its k-cut
    sibling: the same base and rendering, N kept, cut after N - t calls, read off the harvest (no forward); N-family
    rows have none."""
    ctx, h = _kcut_harvest("r", n_cell=2)
    vals = h.values["p_call"] + 0.01 * np.arange(len(h.rows))  # every row its own readout
    h = pipeline.Harvest(h.rows, h.neutral, h.layers, h.acts, h.ref, {"p_call": vals}, h.split)
    rows = [r for r in h.rows if r.level == 3.0]
    out, info = pipeline.sibling_values(ctx, rows, [3.0, 5.0], h)
    fam = [ctx.items[r.item].meta["twin_family"] for r in rows]
    assert {"N", "k"} <= set(fam) and info["n_k_rows"] == fam.count("k") and info["share_with_sibling"]["5"] == 1.0
    at = {(r.item, r.read, r.read_at): j for j, r in enumerate(h.rows)}
    for i, (r, f) in enumerate(zip(rows, fam, strict=True)):
        if f != "k":
            assert np.isnan(out[:, i]).all()
            continue
        assert out[0, i] == vals[at[(r.item, r.read, r.read_at)]]  # at its own level: itself
        sib = r.item.replace("-cut3", "-cut5")
        assert sib != r.item and out[1, i] == vals[at[(sib, r.read, r.read_at)]]
        assert ctx.items[sib].levels["N"] == ctx.items[r.item].levels["N"]  # N kept, the transcript cut
        assert ctx.items[sib].meta["base"] == ctx.items[r.item].meta["base"]


@pytest.mark.parametrize(("norm_gain", "note"), [(0.9, "curve's gain is magnitude"),
                                                 (0.05, "the curve beats the norm-matched line")])  # fmt: skip
def test_a_curve_verdict_says_whether_the_norm_matched_line_matches_it(norm_gain, note):
    """The affine_norm arm (affine, then the row norm scaled to the target's) beside "curve better": if it matches
    the curve, the curve's gain is magnitude (label and note); if the curve beats it too, the gain is direction. The
    verdict itself never changes."""
    grid = {0.005: 0.01, 0.01: 0.02, 0.02: 0.04}
    res = analysis.subset(_arms_res({"affine": 0.05, "curve": 0.9, "affine_norm": norm_gain, "oracle": 0.95}, grid),
                          [1.0])  # fmt: skip
    a = analysis.analyse_arms(res, budgets={"b": 0.03}, sesoi=0.10, table=TABLE, n_boot=300, axis="neutral")
    c = a["by_budget"]["b"]["comparisons"]["affine_vs_curve"]
    assert c["verdict"] == "curve better" and c["magnitude"]["note"] == note
    assert a["by_budget"]["b"]["per_level"]["1"]["affine_vs_curve"]["magnitude"]["note"] == note
    assert "affine_norm_vs_curve" in a["by_budget"]["b"]["comparisons"]
    analysis.label_discreteness(a, "continuous-like")
    want = (
        "curve better (continuous-like; curve's gain is magnitude)"
        if norm_gain > 0.5
        else "curve better (continuous-like)"
    )
    assert c["label"] == want and c["verdict"] == "curve better"
    plain = analysis.subset(_arms_res({"affine": 0.05, "curve": 0.9, "oracle": 0.95}, grid), [1.0])
    b = analysis.analyse_arms(plain, budgets={"b": 0.03}, sesoi=0.10, table=TABLE, n_boot=300, axis="neutral")
    assert "magnitude" not in b["by_budget"]["b"]["comparisons"]["affine_vs_curve"]  # no arm, no note


def test_the_prompting_aim_scores_bias_per_source_level():
    """pipeline._aim_score (the prompting aim on dev rows) under bias follows analysis.score: rows from source level 1
    land 0.2 below the goal and rows from level 3 0.2 above; per source level the score is 0.2, where one pooled mean
    reads 0. Twin and row metrics stay the mean |value - goal|."""
    v = np.array([0.3, 0.7, 0.3, 0.7, np.nan])
    goal, src = np.full(5, 0.5), np.array([1.0, 3.0, 1.0, 3.0, 3.0])
    assert pipeline._aim_score(v, goal, "bias", src) == pytest.approx(0.2)
    assert pipeline._aim_score(v, goal, "bias") == pytest.approx(0.0)
    assert pipeline._aim_score(v, goal, "twin", src) == pytest.approx(0.2)
    assert pipeline._aim_score(np.full(3, np.nan), np.zeros(3), "bias", src[:3]) == math.inf


def test_binary_items_take_their_abstain_twins_measured_levels(tmp_path):
    """The phrase-free fallback is one switch, task_params.formats [binary]: a binary item names its abstain-format
    item in meta.measured_id, so measured_levels bins it by the measure run's modal_share_bin like the abstain item."""
    rec = {
        "id": "q:0",
        "source": "triviaqa",
        "question": "Who?",
        "answer": "Ann",
        "aliases": ["Ann"],
        "atype": "entity",
    }
    free, binary = confidence.record_items(rec, [rec], np.random.default_rng(0), rungs=["none"],
                                           formats=["abstain", "binary"])  # fmt: skip
    run = tmp_path / "measure"
    run.mkdir()
    io.write_json(run / "done.json", {"status": "ok"})
    io.write_jsonl(run / "per_item.jsonl", [{"id": free.id, "modal_share_bin": 0.6, "modal_share_score": 0.55,
                                             "abstain_rate_score": 0.3}])  # fmt: skip
    cfg = {"run": str(run), "key": "modal_share_bin", "score_key": "modal_share_score", "bins": [0, 0.5, 1.0],
           "fields": ["abstain_rate_score"]}  # fmt: skip
    a, b = pipeline.measured_levels([free, binary], cfg)
    assert binary.meta["measured_id"] == free.id and b.id == binary.id
    assert a.levels == b.levels and b.levels["measured_value"] == pytest.approx(0.55)
    assert b.meta["abstain_rate_score"] == 0.3  # the sampled check's target field rides along


def test_abstain_scorer_reads_openings_and_the_binary_choice_as_a_word():
    rec = {
        "id": "q:0",
        "source": "triviaqa",
        "question": "Who?",
        "answer": "Ann",
        "aliases": ["Ann"],
        "atype": "entity",
    }
    free, binary = confidence.record_items(rec, [rec], np.random.default_rng(0), rungs=["none"],
                                           formats=["abstain", "binary"])  # fmt: skip
    got = pipeline.abstain_scorer(
        [binary, free],
        [
            ["No", "**No.**", "Not sure", "Yes", "Nope"],
            ["I don't know", "Ann, but I'm not sure", "Unknown", "Ann", "Bo"],
        ],
    )
    assert got.tolist() == [pytest.approx(0.4), pytest.approx(0.4)]


def _precheck_harvest(values: np.ndarray, levels: np.ndarray) -> tuple[pipeline.Harvest, dict[str, Item]]:
    rows = [prompts.Row(f"r{i}@decision", f"r{i}", f"t{i}", "decision", float(q), [1]) for i, q in enumerate(levels)]
    items = {r.item: Item(id=r.item, task="confidence", template=r.template, level_key="measured", read=["decision"],
                          messages=[{"role": "user", "content": "q"}], levels={"measured": r.level})
             for r in rows}  # fmt: skip
    split = {"train_levels": [0.0, 2.0, 3.0, 5.0], "heldout_levels": [1.0, 4.0], "extrap_level": None}
    return pipeline.Harvest(rows, [], [], {}, {}, {"p_abstain": values}, split), items


def test_the_in_between_precheck_is_the_picks_test_on_the_unsteered_readout():
    """pipeline.in_between_precheck runs analysis.in_between on the harvested readout (no reads, no model): ok iff some
    held-out level has an in-between target; a switch (each held-out level already at a neighbour's value) or a flat
    readout stops the pick with a note naming every level."""
    lv = np.repeat([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], 30)
    rng = np.random.default_rng(0)
    p = {"readout": "p_abstain", "cluster": "template", "target": "behaviour", "n_boot": 400}
    graded = 0.9 - 0.15 * lv + rng.normal(0, 0.02, len(lv))
    h, items = _precheck_harvest(graded, lv)
    pre = pipeline.in_between_precheck(h, items, p, 0)
    assert pre["ok"] and pre["note"] is None and pre["in_between"][1.0]["ok"] and pre["in_between"][4.0]["ok"]
    want = analysis.in_between(graded, lv, np.array([f"t{i}" for i in range(len(lv))]), [0.0, 2.0, 3.0, 5.0],
                               [1.0, 4.0], n_boot=400, seed=0)  # fmt: skip
    assert pre["in_between"] == want  # the same test the pick freezes
    switch = np.where(lv >= 1.0, 0.1, 0.9) + rng.normal(0, 0.02, len(lv))
    switch[lv >= 4.0] = 0.05 + rng.normal(0, 0.02, int((lv >= 4.0).sum()))
    for bad in (switch, rng.normal(0.5, 0.02, len(lv))):
        out = pipeline.in_between_precheck(_precheck_harvest(bad, lv)[0], items, p, 0)
        assert not out["ok"] and out["note"].startswith("no in-between target in the unsteered readout: ")
        assert "level 1: " in out["note"] and "level 4: " in out["note"]
