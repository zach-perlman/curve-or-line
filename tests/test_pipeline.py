"""curveline.pipeline: rows and read positions, splits, matched-KL analysis, planted lines, layer rule, and one hooked
steering pass on a tiny model (CPU, no network)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import tiny

from curveline import chat, geometry, io, pipeline, readouts
from curveline.models import MODELS
from curveline.run import JobSpec
from curveline.tasks import budget, linepos, neutral
from curveline.tasks.base import Item

FIX = Path(__file__).parent / "fixtures"
QWEN = replace(MODELS["qwen3.6-27b"], revision="t")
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
    return pipeline.select(budget.build(p, 0), {"meta.regime": "budget"})[:n]


def test_rows_end_at_the_readout_and_point_at_the_read():
    tok = tiny.tokenizer("gemma2")
    it = linepos.build({"path": FIX / "prose_mini.txt", "widths": [30], "chunk_chars": 150, "min_words": 10}, 0)[0]
    rows = pipeline.make_rows(tok, GEMMA2, [it], level_key="r")
    full = chat.encode(tok, GEMMA2, it.text or "")
    pos = chat.locate(tok, GEMMA2, it.text or "", it.markers)
    for i, r in enumerate(rows[:5]):
        assert r.read_at == -1 and r.ids == full[: pos[r.read] + 1]
        assert r.level == it.gold["pos_levels"]["r"][i] and r.cov["c"] == it.gold["pos_levels"]["c"][i]
    binned = pipeline.make_rows(tok, GEMMA2, [it], level_key="r", level_bin=5, level_range=[0, 9])
    assert {r.level for r in binned} <= {0.0, 5.0}

    tok = tiny.tokenizer("qwen")
    item = _budget_items(1)[0]
    (digit,) = pipeline.make_rows(tok, QWEN, [item], read="digit")
    (decision,) = pipeline.make_rows(tok, QWEN, [item], read="decision")
    assert digit.ids == decision.ids and decision.read_at == -1 and digit.read_at < -1
    assert str(int(item.levels["N"])) in tok.decode(digit.ids[digit.read_at])
    with pytest.raises(ValueError, match="no read"):
        pipeline.make_rows(tok, QWEN, [item], read="nope")


def test_splits_hold_out_levels_and_split_items():
    rows = [
        pipeline.Row(f"i{j}@{lv}", f"i{j}", f"t{j % 3}", "decision", float(lv), [1])
        for lv in range(9)
        for j in range(10)
    ]
    rows = [replace(r, item=f"{r.item}-{r.level}") for r in rows]  # one item per row
    s = pipeline.splits(rows, extrap="max", dev_frac=0.3, seed=0)
    assert s["heldout_levels"] == [1.0, 4.0, 7.0] and s["extrap_level"] == 8.0
    assert not (s["train"] & (s["heldout"] | s["extrap"])).any() and (s["dev"] ^ s["test"]).all()
    assert s["dev"].sum() == 27  # 3 of 10 items per level
    t = pipeline.splits(rows, dev_by="template", dev_frac=0.3, seed=0)
    dev_t = {r.template for r, d in zip(rows, t["dev"], strict=True) if d}
    assert len(dev_t) == 1 and not any(r.template in dev_t for r, d in zip(rows, t["test"], strict=True) if d)
    few = [pipeline.Row(f"r{i}", f"i{i}", "t", "decision", float(i % 6), [1]) for i in range(12)]
    clash = replace(few[0], level=1.0)  # the same row id at a training level (0) and a held-out level (1)
    with pytest.raises(ValueError, match="both train and held-out"):
        pipeline.splits([*few, clash])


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
            ("line", 0.5): [0.6, 0.4],
            ("line", 1.0): [0.2, 0.0],
            ("prompting", np.nan): [0.3, 0.3],
        },
        {("unsteered", 0.0): 0.0, ("line", 0.5): 0.1, ("line", 1.0): 0.3, ("prompting", np.nan): 0.05},
    )
    m = pipeline.at_budget(res, "line", 0.2)
    assert m["error"] == pytest.approx([0.4, 0.2]) and m["lam"][4.0] == pytest.approx(0.75) and m["reached"]
    assert pipeline.at_budget(res, "line", 0.05)["error"] == pytest.approx([0.8, 0.7])
    far = pipeline.at_budget(res, "line", 1.0)
    assert far["error"] == pytest.approx([0.2, 0.0]) and not far["reached"]
    assert pipeline.at_budget(res, "prompting", 0.01)["reached"] is False
    assert pipeline.at_budget(res, "unsteered", 0.2)["error"] == pytest.approx([1.0, 1.0])
    assert pipeline.at_budget(res, "curve", 0.2) == {}


def test_paired_decisions_and_holm():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(20), 10)
    same = pipeline.compare(rng.normal(0.3, 0.02, 200), rng.normal(0.3, 0.02, 200), clusters, 0.1, n_boot=500, seed=0)
    assert same["verdict"] == "line enough" and same["p_equiv"] < 0.05
    better = pipeline.compare(
        np.full(200, 0.5), np.full(200, 0.1) + rng.normal(0, 0.01, 200), clusters, 0.1, n_boot=500, seed=0
    )
    assert better["verdict"] == "curve better" and better["p_superior"] < 0.025
    res = _res(
        {("unsteered", 0.0): [1.0, 1.0], ("line", 1.0): [0.5, 0.5], ("curve", 1.0): [0.5, 0.5]},
        {("unsteered", 0.0): 0.0, ("line", 1.0): 0.2, ("curve", 1.0): 0.2},
    )
    table = {"levels": [0.0, 4.0], "mean": [1.0, 0.0], "sd": [0, 0], "n": [1, 1]}
    a = pipeline.analyse_arms(
        res, budgets={"kl_0.2": 0.2}, sesoi=0.1, table=table, family=[("line_vs_curve", "kl_0.2")], n_boot=200
    )
    assert a["by_budget"]["kl_0.2"]["comparisons"]["line_vs_curve"]["verdict"] == "line enough"
    assert a["holm"][0]["line_enough"] and a["by_budget"]["kl_0.2"]["arms"]["line"]["moved_wrong_way"]["k"] == 0


def test_wrong_way_share_is_circular_for_months():
    table = pipeline.behaviour(np.zeros(12), np.arange(12.0), None, "level")
    assert pipeline.target_values(table, np.array([3.0, 11.0])) == pytest.approx([3.0, 11.0])
    res = {"target": np.array([11.0]), "value0": np.array([1.0, 1.0])}
    m = {"target": np.array([11.0, 11.0]), "value": np.array([0.5, 2.0])}  # 1 -> 0.5 wraps toward 11; 1 -> 2 does not
    assert pipeline.worse_share(res, m, table, period=12)["k"] == 1
    with pytest.raises(ValueError):
        pipeline.behaviour(np.zeros(2), np.zeros(2), None, "nope")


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
    P = pipeline.planted_line(X, q, spacing=spacing, seed=1)
    assert geometry.analyse(P, q, items, n_null=60, n_boot=20, seed=0)["verdict"] == "line"
    with pytest.raises(ValueError, match="spacing"):
        pipeline.planted_line(X, q, spacing="ring", seed=0)


def test_layer_rule_takes_the_earliest_layer_near_the_best_score():
    rule = pipeline.layer_rule({3: 0.5, 5: 0.9, 7: 0.95}, {3: 0.9, 5: 0.6, 7: 0.6}, frac=0.9)
    assert rule["layer"] == 5 and rule["how"] == "rule"  # scores 0.45, 0.54, 0.57: 5 is within 90% of 7
    flat = pipeline.layer_rule({3: 0.5, 5: 0.9}, {3: -0.1, 5: float("nan")})
    assert flat["layer"] == 5 and flat["how"].startswith("no positive")
    assert pipeline.candidates({0: 0.1, 1: 0.5, 2: float("nan"), 3: 0.4}, 2) == [1, 3]
    assert pipeline.layer_list({"n": 2}, 64) == [21, 42] and pipeline.layer_list("all", 3) == [0, 1, 2]
    with pytest.raises(ValueError):
        pipeline.layer_list([5], 4)


def test_organisation_runs_on_cells_with_enough_items():
    rng = np.random.default_rng(0)
    N = np.repeat([3.0, 4.0, 5.0, 6.0], 24)
    k = np.tile(np.repeat([1.0, 2.0, 3.0], 8), 4)
    X = rng.normal(0, 1, (len(N), 8)) + np.outer(N - k, np.eye(8)[0])
    out = pipeline.organisation(X, {"N": N, "k": k}, np.arange(len(N)), {"additive": ["N", "k"]}, 0, 30)
    assert out["additive"]["n_cells"] == 12 and 0 <= out["additive"]["p"] <= 1
    few = pipeline.organisation(X[:10], {"N": N[:10], "k": k[:10]}, np.arange(10), {"coordinate": ["k", "N"]}, 0, 30)
    assert "skipped" in few["coordinate"]


def test_prompting_words_move_to_neutral_prompts():
    item = _budget_items(1)[0]
    arm = budget.prompt_arm(item, 3)
    pre, suf = pipeline.insertion(item, arm)
    assert pre == "" and suf == "\n\n" + budget.ARM_NOTE.format(t=3)
    n = neutral.build()[0]
    moved = pipeline.with_insertion(n, pre, suf)
    assert moved.msgs[0]["content"] == n.msgs[0]["content"] + suf
    raw = pipeline.neutral_items(GEMMA2, 10)
    assert len(raw) == 10 and raw[0].text and len({it.template for it in raw}) == 10
    assert pipeline.with_insertion(raw[0], "Hint. ", "").text == "Hint. " + raw[0].text


def test_zero_edits_change_nothing_through_the_steering_pass():
    """Every arm at lambda 0 (and additive at 0) leaves readouts unchanged and KL at 0: the arms share one hook."""
    model, tok = tiny.model("llama"), tiny.tokenizer("qwen")
    items = _budget_items(4)
    rows = pipeline.make_rows(tok, QWEN, items, read="decision")
    ros = [readouts.for_item(tok, QWEN, it, "p_call") for it in items]
    nrows = pipeline.neutral_rows(tok, QWEN, pipeline.neutral_items(QWEN, 4), positions=1)
    acts = pipeline.harvest(model, tok, rows, [1], {})[0][1]
    fit = pipeline.fit_arms(acts, np.array([r.level for r in rows]), None, k_pca=2)
    table = readouts.behaviour_table(np.ones(len(rows)), np.array([r.level for r in rows]))
    res = pipeline.steer_eval(
        model,
        tok,
        layer=1,
        fit=fit,
        rows=rows,
        ros=ros,
        neutral=nrows,
        targets=[1.0],
        arms=["random", "line", "affine", "curve", "additive"],
        lams=[0.0],
        mults=[0.0],
        table=table,
        bs=3,
    )
    assert len(res["arm"]) == 6 and np.allclose(res["value"], res["value0"][None]) and not res["kl_task"].any()
    assert not res["kl_neutral"].any()
    one = pipeline.steer_eval(
        model,
        tok,
        layer=1,
        fit=fit,
        rows=rows,
        ros=ros,
        neutral=nrows,
        targets=[1.0],
        arms=["line"],
        lams=[1.0],
        table=table,
        bs=3,
    )
    assert (one["kl_task"][1] > 0).all() and (one["kl_neutral"][1] > 0).all()


def test_params_merge_smoke_and_resolve_runs(tmp_path):
    spec = JobSpec(
        id="x",
        exp="exp10_harvest",
        model="qwen3.6-27b",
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
    assert pipeline.fmt(pipeline.rate_ci(3, 10)).endswith("(3/10)") and pipeline.fmt(None) == "n/a"
