"""The prompt cache wired into passes / readouts gives the results of the whole-prompt path (passes.USE_CACHE off):
measure, calibrate, steer_eval (every arm type, scope and source variants, prompting, QA), patching, discreteness, and
the one-pass second readouts (a tool name after the call, two-digit answers). Tiny random models on CPU, fp32."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import tiny
import torch

from curveline import analysis, generate, hooks, io, passes, pipeline, prompts, readouts, steer
from curveline.models import MODELS
from curveline.passes import Scope
from curveline.prompts import Row
from curveline.readouts import Readout
from curveline.tasks.base import Item

LAYER = 1
TOK = tiny.tokenizer("qwen")


def _ids(seed: int, lengths: tuple[int, ...]) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(20, tiny.VOCAB, (n,), generator=g).tolist() for n in lengths]


def _rows() -> list[Row]:
    """Task rows at levels 0..3: decision reads (read_at -1) and anchor reads (read_at -3, readout at the last)."""
    lengths = (14, 22, 19, 27, 16, 25, 21, 18, 24, 15, 20, 26)
    return [Row(f"r{i}", f"it{i}", f"t{i % 3}", "decision", float(i % 4), ids, -1 if i % 4 else -3)
            for i, ids in enumerate(_ids(0, lengths))]  # fmt: skip


def _neutral() -> list[Row]:
    return [Row(f"n{i}", f"n{i}", f"c{i % 2}", "decision", float("nan"), ids, -1)
            for i, ids in enumerate(_ids(1, (9, 13, 11, 15, 12, 10)))]  # fmt: skip


def _qa() -> tuple[list[Row], list[set[int]]]:
    rows = [Row(f"q{i}", f"q{i}", "qa", "decision", 0.0, ids, -1) for i, ids in enumerate(_ids(2, (8, 12, 10, 11)))]
    return rows, [{20 + i, 30 + i} for i in range(len(rows))]


def _p_call() -> Readout:
    return Readout("p_call", {"call": [21, 22, 23]})


def _p_check(path: tuple[int, ...] = (50,)) -> Readout:
    """p_check's shape: P(start) x P(path | start + the template's shared tokens), a follow readout; the default path
    is the name's one token, (42, 50) Qwen's glued case ("=", "verify": appended ends in path[:-1])."""
    return Readout("p_check", {"call": [21, 22, 23]}, follow=((40, 41, 42), path))


def _p_open() -> Readout:
    """p_refuse's shape (readouts.opening_readout): standalone first tokens plus whole paths past an ambiguous first
    token, one appended prefix per branch; two prefixes of one length read different tokens in the same chunk."""
    return Readout("p_refuse", {"refuse": [24, 25]},
                   branches=(((40,), (50, 51)), ((40, 41), (52,)), ((43, 44), (53,)), ((43, 44, 45), (54,))))  # fmt: skip


def _fit(model: Any, rows: list[Row]) -> tuple[steer.Fit, np.ndarray]:
    acts = passes.harvest(model, TOK, rows, [LAYER], {})[0][LAYER]
    return analysis.fit_arms(acts, np.array([r.level for r in rows]), None, k_pca=2), acts


def both(monkeypatch: pytest.MonkeyPatch, fn: Any) -> tuple[Any, Any]:
    """fn() with the prompt cache on, then off (the whole-prompt path)."""
    monkeypatch.setattr(passes, "USE_CACHE", True)
    new = fn()
    monkeypatch.setattr(passes, "USE_CACHE", False)
    old = fn()
    return new, old


def close(a: Any, b: Any, atol: float) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.allclose(a, b, atol=atol, equal_nan=True))


SLOW = pytest.mark.slow


@pytest.mark.parametrize(
    ("family", "ro_kind"),
    [("qwen3_5", "p_check"), ("qwen3_5", "p_check_path"), ("qwen3_5", "p_open"), ("qwen3_5", "mixed"),
     *[pytest.param(f, r, marks=SLOW) for f, r in [("qwen3_5", "p_call"), ("qwen3_5", "digits"), ("gemma4", "p_call"),
                                                   ("gemma4", "p_check"), ("gemma4", "digits"), ("gemma4", "p_open")]]],
)  # fmt: skip
def test_measure_cached_matches_whole_prompts(monkeypatch, family, ro_kind):
    model = tiny.model(family)
    rows = _rows()
    kinds = {"p_call": _p_call(), "p_check": _p_check(), "p_check_path": _p_check((42, 50)), "p_open": _p_open(),
             "digits": readouts.digit_readout(TOK, 19)}  # fmt: skip
    mix = [kinds["p_call"], kinds["p_open"], kinds["p_check"]]
    ros = [mix[i % 3] for i in range(len(rows))] if ro_kind == "mixed" else [kinds[ro_kind]] * len(rows)
    d = model.config.get_text_config().hidden_size
    u = torch.randn(d, generator=torch.Generator().manual_seed(3))
    plain = steer.add_fn(u.numpy(), 1.5)
    scope = Scope(((0, steer.add_fn(u.numpy(), 0.8)), (1, steer.add_fn(u.numpy(), -0.5))), back=2)
    source = [Scope(((0, steer.add_fn(u.numpy(), 2.0)),), at=r.read_at - 5, span=1) for r in rows]
    for fn_of in (lambda i: plain, lambda i: scope, lambda i: source[i], lambda i: None if i % 2 else plain):

        def go(fn_of=fn_of) -> dict:
            clean = passes.measure(model, TOK, rows, keep=True, bs=4)["lp"]
            return passes.measure(model, TOK, rows, ros=ros, layer=LAYER, fn_of=fn_of, clean=clean,
                                  read_layers=[LAYER, 2], bs=4)  # fmt: skip

        new, old = both(monkeypatch, go)
        assert close(new["value"], old["value"], 1e-5)
        assert close(new["kl"], old["kl"], 2e-6)
        assert all(close(new["acts"][ly], old["acts"][ly], 1e-4) for ly in (LAYER, 2))
    assert float(np.max(new["kl"])) > 1e-3  # the edits do something


@pytest.mark.parametrize("family", ["qwen3_5", pytest.param("gemma4", marks=SLOW)])
def test_one_pass_second_readouts_match_two_forwards(family):
    """next_probs reads the prompt's last position and the appended tokens in one forward: the same as the first
    forward on the prompt times one forward per later read: the name token after the appended tokens, a glued path's
    tokens one by one, an opening's path past its first token, a second digit."""
    model = tiny.model(family)
    seqs = _ids(4, (12, 17, 9, 21))
    d = model.config.get_text_config().hidden_size
    fn = steer.add_fn(np.ones(d) / np.sqrt(d), 3.0)
    for ro in (_p_check(), _p_check((42, 50)), _p_open(), readouts.digit_readout(TOK, 19),
               readouts.digit_readout(TOK, 29)):  # fmt: skip
        for edits in ((), [hooks.Edit(LAYER, fn, start=-1)], [hooks.Edit(0, fn, start=-3, span=1)]):
            got = readouts.next_probs(model, TOK, seqs, ro, edits=edits, bs=3)
            first = generate.next_token_probs(model, TOK, seqs, ro.candidates, edits=edits, bs=3)
            secs = []
            for v, app in enumerate(readouts.appended(TOK, ro)):
                sec = np.ones((len(seqs), 1))
                for q, cands in readouts.second_reads(ro, v):  # read q: the forward over app cut q + 1 tokens early
                    cut = len(app) + q + 1
                    sec = sec * generate.next_token_probs(model, TOK, [[*s, *app[:cut]] for s in seqs], cands,
                                                          edits=readouts._appended(edits, cut), bs=3)  # fmt: skip
                secs.append(sec)
            assert np.allclose(got, readouts.combine(ro, first, secs), atol=1e-6)
            assert got.shape == (len(seqs), len(ro.labels))


@pytest.mark.parametrize("axis", ["task", pytest.param("neutral", marks=SLOW)])
def test_calibrate_keeps_the_same_lambdas(monkeypatch, axis):
    model = tiny.model("qwen3_5")
    rows = _rows() if axis == "task" else _neutral()
    fit, _ = _fit(model, _rows())
    lams = [0.001, 0.01, 0.1, 0.5, 1.0, 2.0]

    def go() -> list[list[float]]:
        clean = passes.measure(model, TOK, rows, keep=True, bs=4)["lp"]
        return [passes.calibrate(model, TOK, rows, clean, lambda lam, k=k: steer.arm_fn(fit, "random", 1.0, lam, rng=k),
                                 lams, [1e-4, 1e-2], layer=LAYER, bs=4) for k in range(3)]  # fmt: skip

    new, old = both(monkeypatch, go)
    assert new == old and all(0 < len(x) < len(lams) for x in new)


def _steer_kwargs(model: Any) -> dict[str, Any]:
    rows = _rows()
    fit, acts = _fit(model, rows)
    lv = np.array([r.level for r in rows])
    table = readouts.behaviour_table(np.linspace(0.2, 0.8, len(rows)), lv)
    true = {t: acts[lv == t].mean(0) for t in (1.0, 2.0)}
    cent = {q: acts[lv == q].mean(0) for q in (0.0, 1.0, 2.0, 3.0)}
    pos = [r.read_at - 4 if i % 3 else None for i, r in enumerate(rows)]  # the source token; None: none in the item

    def source(t: float, lam: float) -> dict:
        fn = steer.arm_fn(fit, "affine", t, lam)
        return {"rows": [Scope(((0, fn),), at=a, span=1) if a is not None else fn for a in pos], "other": fn}

    extra = {
        "oracle": lambda t, lam: steer.span_fn(fit.pca, true[t], lam),
        "oracle_shift": lambda t, lam: {
            **{q: steer.add_fn(true[t] - c, lam) for q, c in cent.items()},
            "other": steer.add_fn(true[t] - fit.mean, lam),
        },
        "curve_shuffled": lambda t, lam: steer.arm_fn(fit, "curve", t + 0.5, lam),
        "affine@scope": lambda t, lam: Scope(
            ((1, steer.arm_fn(fit, "affine", t, lam)), (2, steer.arm_fn(fit, "affine", t, lam))), back=2
        ),
        "affine@source": source,
    }
    more = [[*r.ids[:2], 33, 34, *r.ids[2:]] for r in rows]  # the prompting arm: words added early
    prompt_rows = {t: [Row(f"{r.id}+p", r.item, r.template, r.read, r.level, ids, -1) for r, ids in zip(rows, more, strict=True)]
                   for t in (1.0,)}  # fmt: skip
    nrows = _neutral()
    neutral_prompt_rows = {
        1.0: [Row(f"{r.id}+p", r.item, r.template, r.read, r.level, [33, *r.ids], -1) for r in nrows]
    }
    qa, gold = _qa()
    return dict(layer=LAYER, fit=fit, rows=rows, neutral=nrows, targets=[1.0, 2.0], table=table, extra=extra,
                prompt_rows=prompt_rows, neutral_prompt_rows=neutral_prompt_rows, qa=qa, qa_gold=gold, bs=4,
                arms=["prompting", "random", "affine", "curve", "chord", "snap", *extra],
                lams=[0.01, 0.3, 1.0], random_dirs=2, budgets=[1e-3], anchor_targets=[1.0], calib_rows=4)  # fmt: skip


@pytest.mark.parametrize(
    ("family", "ro_kind"),
    [("qwen3_5", "p_call"), *[pytest.param(f, r, marks=SLOW) for f, r in
                              [("qwen3_5", "p_check"), ("gemma4", "p_call"), ("gemma4", "p_check")]]],
)  # fmt: skip
def test_steer_eval_every_arm_matches_whole_prompts(monkeypatch, family, ro_kind):
    model = tiny.model(family)
    kw = _steer_kwargs(model)
    ro = _p_call() if ro_kind == "p_call" else _p_check()
    kw["ros"] = [ro] * len(kw["rows"])
    snap_choice = {2.0: "snap_hi"} if ro_kind == "p_check" else None  # the pick's neighbour for one target
    new, old = both(monkeypatch, lambda: passes.steer_eval(model, TOK, snap=snap_choice, **kw))
    assert new["arm"].tolist() == old["arm"].tolist() and np.array_equal(new["lam"], old["lam"], equal_nan=True)
    assert np.array_equal(new["target"], old["target"])
    names = set(new["arm"].tolist())
    assert {"unsteered", "prompting", "random_0", "random_1", "affine", "curve", "chord", "oracle", "oracle_shift",
            "curve_shuffled", "affine@scope", "affine@source"} <= names  # fmt: skip
    assert {"snap_lo", "snap_hi"} <= names or "snap" in names
    assert close(new["value"], old["value"], 1e-5) and close(new["error"], old["error"], 1e-5)
    assert close(new["kl_task"], old["kl_task"], 2e-6) and close(new["kl_neutral"], old["kl_neutral"], 2e-6)
    assert close(new["acc_qa"], old["acc_qa"], 0.0)
    steered = ~np.isin(new["arm"], ["unsteered", "prompting"])
    assert float(new["kl_task"][steered].max()) > 1e-3 and float(new["kl_neutral"][steered].max()) > 1e-3


@SLOW
def test_patching_and_discreteness_match_whole_prompts(monkeypatch):
    model = tiny.model("qwen3_5")
    rows = _rows()
    ros = [_p_call()] * len(rows)
    fit, acts = _fit(model, rows)
    lv = np.array([r.level for r in rows])
    table = readouts.behaviour_table(np.linspace(0.2, 0.8, len(rows)), lv)

    def patch() -> dict:
        return passes.patching(model, TOK, layer=LAYER, fit=fit, rows=rows, ros=ros, targets=[1.0, 2.0],
                               target_acts={t: acts[lv == t].mean(0) for t in (1.0, 2.0)}, table=table, floor=0.0,
                               n_random=2, n_boot=200, bs=4)  # fmt: skip

    new, old = both(monkeypatch, patch)
    for kind in ("sufficiency", "necessity"):
        for name, v in old[kind].items():
            if not isinstance(v, dict) or "mean" not in v:  # labels such as "role" sit beside the estimates
                assert v == new[kind][name], (kind, name)
                continue
            assert v["mean"] == pytest.approx(new[kind][name]["mean"], abs=1e-5), (kind, name)

    def disc() -> dict:
        return passes.discreteness(model, TOK, layer=LAYER, fit=fit, rows=rows[:6], ros=ros[:6], acts=acts,
                                   levels=lv, per_step=2, n_random=2, bs=4)  # fmt: skip

    new, old = both(monkeypatch, disc)
    assert close(new["sensitivity"], old["sensitivity"], 1e-4) and close(new["random"], old["random"], 1e-4)
    assert new["verdict"] == old["verdict"]


def test_patching_matches_whole_prompts_fast(monkeypatch):
    """The default run's patching case (the full one with discreteness is marked slow)."""
    model = tiny.model("llama")
    rows = _rows()[:8]
    ros = [_p_call()] * len(rows)
    fit, acts = _fit(model, rows)
    lv = np.array([r.level for r in rows])
    table = readouts.behaviour_table(np.linspace(0.2, 0.8, len(rows)), lv)

    def patch() -> dict:
        return passes.patching(model, TOK, layer=LAYER, fit=fit, rows=rows, ros=ros, targets=[1.0],
                               target_acts={1.0: acts[lv == 1.0].mean(0)}, table=table, floor=0.0, n_random=1,
                               n_boot=100, bs=4)  # fmt: skip

    new, old = both(monkeypatch, patch)
    for kind in ("sufficiency", "necessity"):
        for name, v in old[kind].items():
            if not isinstance(v, dict) or "mean" not in v:  # labels such as "role" sit beside the estimates
                assert v == new[kind][name], (kind, name)
                continue
            assert v["mean"] == pytest.approx(new[kind][name]["mean"], abs=1e-5), (kind, name)


def test_budget_source_arm_matches_whole_prompts(tmp_path, monkeypatch):
    """The budget source-token arms (pipeline.source_arms / source_edits, as in test_pipeline's
    test_source_arm_steers_the_stated_budget_at_the_digit): per row, an edit at the budget digit (token 1, absolute
    `at`, span 1) toward N' = r* + k, None for rows outside the harvested N or without a digit row; nothing on the
    neutral and QA rows. The cache stops before the digit; results equal the whole-prompt path."""
    model = tiny.model("qwen3_5")
    d = model.config.get_text_config().hidden_size
    rng = np.random.default_rng(0)
    Ns = (9, 10, 11, 12)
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
        ids = [7, 20 + N, 33, *range(40, 46 + r)]  # the digit is token 1; the transcript after it varies by row
        items.append(it)
        rows.append(Row(f"b{j}@decision", it.id, it.template, "decision", float(r), ids, -1, {"N": N, "k": N - r}))
        srows.append(Row(f"b{j}@digit", it.id, it.template, "digit", float(N), ids, 1 - len(ids), {"r": r}))
        acts.append(rng.normal(size=d))
        sacts.append(curve[N] + 0.01 * rng.normal(size=d))
    neutral = _neutral()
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
    from dataclasses import replace

    ctx = pipeline.Ctx(model, None, replace(MODELS["qwen3.6-27b"], revision="t"), {it.id: it for it in items}, p, 0)
    ev = [i for i in range(len(rows)) if split["test"][i] and split["train"][i]]
    eval_rows = [rows[i] for i in ev]
    src = pipeline.source_arms(ctx, h, 0, eval_rows, split["train"])
    assert src is not None
    extra = {f"{a}@source": pipeline.source_edits(src, a, 0) for a in ("affine", "curve")}
    fit = analysis.fit_arms(
        np.array(acts)[split["train"]], np.array([r.level for r in rows])[split["train"]], None, k_pca=2
    )
    lv = np.array([r.level for r in eval_rows])
    kw: dict[str, Any] = dict(layer=0, fit=fit, rows=eval_rows, ros=[_p_call()] * len(eval_rows), neutral=neutral, targets=[4.0],
              arms=["affine", "affine@source", "curve@source"], lams=[0.3, 1.0],
              table=readouts.behaviour_table(np.linspace(0.2, 0.8, len(eval_rows)), lv), extra=extra, bs=4)  # fmt: skip
    new, old = both(monkeypatch, lambda: passes.steer_eval(model, TOK, **kw))
    assert new["arm"].tolist() == old["arm"].tolist()
    assert close(new["value"], old["value"], 1e-5) and close(new["kl_task"], old["kl_task"], 2e-6)
    assert close(new["kl_neutral"], old["kl_neutral"], 2e-6)
    at_src = np.isin(new["arm"], ["affine@source", "curve@source"])
    none = np.array([e is None for e in extra["curve@source"](4.0, 1.0)["rows"]])
    assert none.any() and (~none).any()
    assert float(new["kl_task"][at_src][:, ~none].max()) > 1e-6  # the digit edit reaches the decision token
    assert not new["kl_task"][at_src][:, none].any() and not new["kl_neutral"][at_src].any()  # no edit: KL 0
