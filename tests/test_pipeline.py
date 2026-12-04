"""curveline.pipeline: rows and read positions, splits, matched-KL analysis, planted lines, layer rule, and one hooked
steering pass on a tiny model (CPU, no network)."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import tiny

from curveline import analysis, chat, geometry, io, passes, pipeline, prompts, readouts, report
from curveline.models import MODELS
from curveline.run import JobSpec, load_spec
from curveline.tasks import budget, linepos, neutral
from curveline.tasks.base import Item

FIX = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parents[1]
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
    m = analysis.at_budget(res, "line", 0.2)
    assert m["error"] == pytest.approx([0.4, 0.2]) and m["lam"][4.0] == pytest.approx(0.75) and m["reached"]
    assert analysis.at_budget(res, "line", 0.1)["error"] == pytest.approx([0.6, 0.4])  # exactly the first lambda
    below = analysis.at_budget(res, "line", 0.05)  # below the first lambda's KL: never read toward unsteered
    assert np.isnan(below["error"]).all() and below["unreached"] == [4.0] and below["status"][4.0] == "unreached"
    far = analysis.at_budget(res, "line", 1.0)
    assert far["error"] == pytest.approx([0.2, 0.0]) and not far["reached"] and far["status"][4.0] == "capped"
    assert analysis.at_budget(res, "prompting", 0.01)["reached"] is False
    assert analysis.at_budget(res, "unsteered", 0.2)["error"] == pytest.approx([1.0, 1.0])
    assert analysis.at_budget(res, "curve", 0.2) == {}


def test_paired_decisions_and_holm():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(20), 10)
    same = analysis.compare(rng.normal(0.3, 0.02, 200), rng.normal(0.3, 0.02, 200), clusters, 0.1, n_boot=500, seed=0)
    assert same["verdict"] == "line enough" and same["p_equiv"] < 0.05
    better = analysis.compare(
        np.full(200, 0.5), np.full(200, 0.1) + rng.normal(0, 0.01, 200), clusters, 0.1, n_boot=500, seed=0
    )
    assert better["verdict"] == "curve better" and better["p_superior"] < 0.025
    res = _res(
        {("unsteered", 0.0): [1.0, 1.0], ("line", 1.0): [0.5, 0.5], ("curve", 1.0): [0.5, 0.5]},
        {("unsteered", 0.0): 0.0, ("line", 1.0): 0.2, ("curve", 1.0): 0.2},
    )
    table = {"levels": [0.0, 4.0], "mean": [1.0, 0.0], "sd": [0, 0], "n": [1, 1]}
    a = analysis.analyse_arms(
        res, budgets={"kl_0.2": 0.2}, sesoi=0.1, table=table, family=[("line_vs_curve", "kl_0.2")], n_boot=200
    )
    assert a["by_budget"]["kl_0.2"]["comparisons"]["line_vs_curve"]["verdict"] == "line enough"
    assert a["holm"][0]["line_enough"] and a["by_budget"]["kl_0.2"]["arms"]["line"]["moved_wrong_way"]["k"] == 0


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
    assert pre == "" and suf == "\n\n" + budget.ARM_NOTE.format(t=3)
    n = neutral.build()[0]
    moved = prompts.with_insertion(n, pre, suf)
    assert moved.msgs[0]["content"] == n.msgs[0]["content"] + suf
    raw = prompts.neutral_items(GEMMA2, 10)
    assert len(raw) == 10 and raw[0].text and len({it.template for it in raw}) == 10
    assert prompts.with_insertion(raw[0], "Hint. ", "").text == "Hint. " + raw[0].text


def test_zero_edits_change_nothing_through_the_steering_pass():
    """Every arm at lambda 0 (and additive at 0) leaves readouts unchanged and KL at 0: the arms share one hook."""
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
        arms=["random", "line", "affine", "curve", "additive"],
        lams=[0.0],
        mults=[0.0],
        table=table,
        bs=3,
    )
    assert len(res["arm"]) == 6 and np.allclose(res["value"], res["value0"][None]) and not res["kl_task"].any()
    assert not res["kl_neutral"].any()
    one = passes.steer_eval(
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
    assert report.fmt(analysis.rate_ci(3, 10)).endswith("(3/10)") and report.fmt(None) == "n/a"


def _arms_res(gains: dict[str, float], kls: dict[float, float], n: int = 300, seed: int = 0) -> dict:
    """/tmp/review/vacuous.py's setup: 3 targets, 8 uneven templates, per-arm error reductions per unit lambda."""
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
    """/tmp/review/vacuous.py: the curve removes 9x more error per lambda, but the first lambda's KL (1.5 nats) is far
    above the anchored budget (0.03). Interpolating both arms toward the unsteered point called that 'line enough'."""
    res = _arms_res({"line": 0.05, "curve": 0.45}, {0.05: 1.5, 0.1: 3.0, 0.2: 6.0})
    family = [("line_vs_curve", "anchor")]
    a = analysis.analyse_arms(res, budgets={"anchor": 0.03}, sesoi=0.10, table=TABLE, family=family, n_boot=500)
    entry = a["by_budget"]["anchor"]
    c = entry["comparisons"]["line_vs_curve"]
    assert c["verdict"] == "unreached" and c["unreached_targets"] == [1.0, 4.0, 7.0] and "estimate" not in c
    assert entry["arms"]["line"]["error"]["mean"] is None and entry["arms"]["line"]["lam"] == {
        1.0: None,
        4.0: None,
        7.0: None,
    }
    assert "holm" not in a  # nothing to correct: no verdict entered the family
    assert entry["comparisons"]["unsteered_vs_line"]["verdict"] == "unreached"
    reached = analysis.analyse_arms(res, budgets={"kl_1.5": 1.5}, sesoi=0.10, table=TABLE, n_boot=500)
    assert reached["by_budget"]["kl_1.5"]["comparisons"]["line_vs_curve"]["verdict"] == "curve better"


def test_line_enough_needs_the_steerability_gate():
    """Inside the grid, but neither arm moves the error by more than the SESOI: equivalence would be vacuous."""
    grid = {0.005: 0.01, 0.01: 0.02, 0.02: 0.04}
    weak = _arms_res({"line": 0.01, "curve": 0.012}, grid)
    a = analysis.analyse_arms(weak, budgets={"b": 0.03}, sesoi=0.10, table=TABLE, family=[("line_vs_curve", "b")],
                              n_boot=500)  # fmt: skip
    c = a["by_budget"]["b"]["comparisons"]["line_vs_curve"]
    assert c["verdict"] == "not steerable" and not c["steerability"]["steerable"]
    assert stats_tost_inside(c) and not a["holm"][0]["line_enough"]
    strong = _arms_res({"line": 0.5, "curve": 0.5}, grid)
    b = analysis.analyse_arms(strong, budgets={"b": 0.03}, sesoi=0.10, table=TABLE, family=[("line_vs_curve", "b")],
                              n_boot=500)  # fmt: skip
    c2 = b["by_budget"]["b"]["comparisons"]["line_vs_curve"]
    assert c2["steerability"]["steerable"] and c2["steerability"]["lo"] > 0.1
    assert c2["verdict"] == "line enough" and b["holm"][0]["line_enough"]
    assert c2["n_clusters"] == 8 and c2["ci90_t"] is not None  # 8 templates: the small-G t interval is computed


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
            conds[("line", lam, h)] = (1 - lam) * v0 + lam * goal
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
    line, zero = analysis.at_budget(pull, "line", 0.1), analysis.at_budget(pull, "unsteered", 0.0)
    assert np.mean(line["error"]) < 0.5 * np.mean(zero["error"])  # the old 1 - e_line / e_0 called this efficacy
    eff = analysis.contrast_efficacy(pull, "line", 0.1, table)
    assert eff["efficacy"] == pytest.approx(0.0, abs=1e-9) and eff["lam"] == pytest.approx(1.0)
    track, _ = _contrast_res("track")
    assert analysis.contrast_efficacy(track, "line", 0.1, table)["efficacy"] == pytest.approx(1.0)
    mid = analysis.contrast_efficacy(track, "line", 0.055, table)  # halfway between the lambdas' KL
    assert mid["lam"] == pytest.approx(0.55) and 0 < mid["efficacy"] < 1
    below = analysis.contrast_efficacy(track, "line", 0.001, table)
    assert below["status"] == "unreached" and np.isnan(below["efficacy"])


def _qwen_like_tokenizer():
    """/tmp/review/linepos_leak.py: Qwen's pre-tokenizer regex glues punctuation to a following newline (",\n")."""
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
    tok, spec = _qwen_like_tokenizer(), MODELS["qwen3-8b"]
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
    """Audit 4 Dec: the share of word ends that are not read is flat in r (it was ~30% at r <= 1, 0 at r >= 15 when
    the token-alignment check dropped punctuation-final words before a newline only)."""
    tok, spec = _qwen_like_tokenizer(), MODELS["qwen3-8b"]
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


def test_budget_harvest_spec_does_not_confound_r_with_n():
    """Audit 4 Dec: with N 3..12 the mean budget N rose from about 7.5 at r = 0 to 10.5 at r = 8. The committed harvest
    spec (and its smoke version) has the same N mix at every r inside level_range."""
    spec = load_spec(ROOT / "jobs/exp10_harvest/budget_qwen36_pilot.yaml")
    for smoke in (False, True):
        p = pipeline.params_of(spec.model_copy(update={"smoke": smoke}), pipeline.DEFAULTS, pipeline.SMOKE)
        lo, hi = p["level_range"]
        mix: dict[float, Counter] = {}
        for it in pipeline.task_items(p["task"], p["task_params"], p["where"], 0):
            if lo <= it.levels["r"] <= hi:
                mix.setdefault(it.levels["r"], Counter())[it.levels["N"]] += 1
        assert sorted(mix) == list(map(float, range(int(lo), int(hi) + 1)))
        assert len({tuple(sorted(c.items())) for c in mix.values()}) == 1  # identical N counts at every r
    assert sum(next(iter(mix.values())).values()) >= 2


def test_per_level_caps_each_level_or_spreads_a_total():
    lv = np.repeat([0.0, 1.0, 2.0], [5, 3, 8])
    idx = prompts.per_level(lv, 2, seed=0)
    assert Counter(lv[idx].tolist()) == {0.0: 2, 1.0: 2, 2.0: 2} and (np.diff(idx) > 0).all()
    assert (prompts.per_level(lv, 4, seed=0, total=True) == prompts.per_level(lv, 2, seed=0)).all()  # ceil(4 / 3)
    assert len(prompts.per_level(lv, None, seed=0)) == len(prompts.per_level(lv, 99, seed=0, total=True)) == 16
    assert (prompts.per_level(lv, 2, seed=0) == prompts.per_level(lv, 2, seed=0)).all()
