from __future__ import annotations

import importlib.util
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tiny

from curveline import pipeline, readouts
from curveline.models import MODELS
from curveline.run import load_spec
from curveline.tasks import months as M

ROOT = Path(__file__).resolve().parents[1]
PROBLEMS = 12 * 11 * 2  # start x offsets 1..11 x (after, before)
RENDERINGS = (3 + 1) * 2  # each direction's 3 raw templates + 1 chat question, x 2 offset forms


def test_grid_answers_and_candidates():
    items = M.build()
    assert len(items) == PROBLEMS * RENDERINGS and len({i.id for i in items}) == len(items)
    it = next(i for i in items if i.id == "months-raw-after_is-word-s02-o2")
    assert it.text == "Two months after March is" and it.gold["answer"] == "May" and it.levels["target"] == 4
    one = next(i for i in items if i.id == "months-raw-after_is-digit-s11-o1")
    assert one.text == "1 month after December is" and one.gold["answer"] == "January" and one.levels["target"] == 0
    back = next(i for i in items if i.id == "months-raw-before_is-word-s01-o11")
    assert back.text == "Eleven months before February is" and back.gold["answer"] == "March"
    assert back.levels["offset"] == -11 and back.meta["direction"] == "before"
    ago = next(i for i in items if i.id == "months-raw-if_ago-digit-s00-o3")
    assert ago.text == "If it is January now, then 3 months ago it was" and ago.gold["answer"] == "October"
    chat = next(i for i in items if i.meta["kind"] == "chat")
    assert chat.prefill == "It is" and chat.msgs[0]["content"].startswith("What month is")
    assert any("before" in i.msgs[0]["content"] for i in items if i.meta["kind"] == "chat")
    assert M.candidates()[4] == " May" and len(M.candidates()) == 12
    for i in items:
        assert i.gold["candidates"][int(i.levels["target"])] == " " + i.gold["answer"]
        assert (i.levels["start"] + i.levels["offset"]) % 12 == i.levels["target"]
    # every target month appears equally often: the circle is sampled evenly
    assert len(set(Counter(int(i.levels["target"]) for i in items).values())) == 1
    assert {i.meta["direction"] for i in M.build({"directions": ["after"]})} == {"after"}


def test_prompt_arm():
    items = M.build({"kinds": ["raw", "chat"], "templates": ["after_is"], "offset_forms": ["word"]})
    raw = M.prompt_arm(items[0], 7)
    assert (
        raw.text is not None and raw.text.startswith("Hint: the answer is August.\n") and raw.levels["target_arm"] == 7
    )
    chat = M.prompt_arm(next(i for i in items if i.messages is not None), 3)
    assert chat.msgs[0]["content"].endswith("Hint: the answer is April.") and chat.prefill == "It is"
    assert chat.meta["arm"] == "prompt"


def test_base_is_the_start_offset_problem():
    items = M.build()
    bases = Counter(i.meta["base"] for i in items)
    assert len(bases) == PROBLEMS and set(bases.values()) == {RENDERINGS}  # templates x offset forms share a problem
    it = next(i for i in items if i.id == "months-raw-after_is-word-s02-o2")
    assert it.meta["base"] == "months-s02-o+2"
    per_month = defaultdict(set)
    for i in items:
        per_month[int(i.levels["target"])].add(i.meta["base"])
    assert {len(v) for v in per_month.values()} == {22}  # >= 16 problems per month: the pick's noise rule needs them


@pytest.fixture
def months_readout(monkeypatch):
    """The tiny tokenizer shares first tokens between month names ("J", "M", "A"): give months twelve own ids."""
    real = readouts.for_item

    def for_item(tok: Any, spec: Any, item: Any, which: str, **kw: Any) -> readouts.Readout:
        if which == "months":
            return readouts.Readout("months", {str(i): [60 + i] for i in range(12)}, to_level=lambda p: p.argmax(-1))
        return real(tok, spec, item, which, **kw)

    monkeypatch.setattr(readouts, "for_item", for_item)


def months_ctx(path: str, task_params: dict | None = None) -> tuple[pipeline.Ctx, pipeline.Harvest]:
    """The committed spec's months task (full, not smoke) on a tiny model: its real items, rows, splits, one layer."""
    spec = load_spec(ROOT / "jobs" / path)
    mod = importlib.util.spec_from_file_location("exp01", ROOT / "scripts" / "exp01_known_curves.py")
    assert mod is not None and mod.loader is not None
    exp01 = importlib.util.module_from_spec(mod)
    mod.loader.exec_module(exp01)
    base = pipeline.params_of(spec, {**pipeline.DEFAULTS, **exp01.DEFAULTS}, pipeline.SMOKE)
    p = {**base, **base["tasks"]["months"], "task": "months", "layers": [1]}
    if task_params is not None:
        p["task_params"] = {**p["task_params"], **task_params}
    items = pipeline.task_items("months", p["task_params"], p["where"], spec.seeds[0])
    mspec = replace(MODELS[spec.model], revision="test")
    ctx = pipeline.Ctx(tiny.model("llama"), tiny.tokenizer("qwen"), mspec, {i.id: i for i in items}, p, spec.seeds[0])
    return ctx, pipeline.build_harvest(ctx, items)


def pick_noise_rule(ctx: pipeline.Ctx, h: pipeline.Harvest) -> list[dict[str, int]]:
    """The pick's span_k path (pipeline.pick: dev training rows, two cross-fit folds, each fold's own k, then the
    frozen curve_k); returns each fold fit's problems per training month."""
    dev_train = h.split["dev"] & h.split["train"]
    idx, _, _ = pipeline._eval_rows(ctx, h, dev_train, ctx.p["n_pick"], ctx.seed, max_share=0.5)
    _, masks = pipeline.crossfit(ctx, h, dev_train, idx)
    assert len(masks) == 2
    counts = []
    for m in masks:
        per = defaultdict(set)
        for i in np.flatnonzero(m):
            per[int(h.levels[i])].add(ctx.items[h.rows[i].item].meta["base"])
        counts.append({k: len(v) for k, v in per.items()})
        assert pipeline.fit_k(ctx, h, 1, m)["k"] >= 2
    assert pipeline.curve_k(ctx, h, 1)["k"] >= 2
    return counts


@pytest.mark.parametrize(
    "path",
    [
        "explore/months_curve_check_qwen38.yaml",
        "exp01_known_curves/qwen38.yaml",
        "explore/months_late_check_qwen38.yaml",
        "explore/months_copy_check_qwen38.yaml",
    ],
)
def test_pick_noise_rule_runs_on_the_real_months_items(path, months_readout):
    """The H200 crash of 2026-12-12 (months_curve_check: _draw_halves "need >= 2 items per level" in the pick's span_k):
    with 22 problems per month the 30% dev split keeps 7 per month and each fold's fit at least 3."""
    ctx, h = months_ctx(path)
    dev = defaultdict(set)
    for i in np.flatnonzero(h.split["dev"]):
        dev[int(h.levels[i])].add(ctx.items[h.rows[i].item].meta["base"])
    assert {len(v) for v in dev.values()} == {7}
    for c in pick_noise_rule(ctx, h):
        assert set(c) == set(h.split["train_levels"]) and min(c.values()) >= 3


def test_the_old_six_problems_per_month_crash_the_pick(months_readout):
    """Known-bad: the old grid (offsets 1..6, after only: 6 problems per month, 2 in dev) fails as on the H200."""
    ctx, h = months_ctx(
        "explore/months_curve_check_qwen38.yaml", {"offsets": [1, 2, 3, 4, 5, 6], "directions": ["after"]}
    )
    with pytest.raises(ValueError, match="need >= 2 items per level"):
        pick_noise_rule(ctx, h)


def test_copy_items_name_the_month_once_and_anchor_on_it():
    items = M.build({"kinds": ["copy"]})
    assert len(items) == 12 * len(M.SUBJECTS) * len(M.COPY_TEMPLATES) and len({i.id for i in items}) == len(items)
    it = next(i for i in items if i.id == "months-copy-copy_so-s02-x00")
    assert (
        it.text == "The conference is in March. So the conference is in the month of" and it.gold["answer"] == "March"
    )
    for i in items:
        a = i.meta["anchors"][M.COPY_ANCHOR]
        assert i.text[a["start"] : a["end"]] == i.gold["answer"] == M.MONTHS[int(i.levels["target"])]
        assert (
            sum(i.text.count(m) for m in M.MONTHS) == 1
            and i.levels["offset"] == 0
            and i.text.endswith((" of", " is", " in"))
        )
    per_month = defaultdict(set)
    for i in items:
        per_month[int(i.levels["target"])].add(i.meta["base"])
    assert {len(v) for v in per_month.values()} == {len(M.SUBJECTS)} == {22}
    arm = M.prompt_arm(it, 7)  # the hint line shifts a raw item's anchor offsets
    a = arm.meta["anchors"][M.COPY_ANCHOR]
    assert arm.text[a["start"] : a["end"]] == "March" and it.meta["anchors"][M.COPY_ANCHOR]["start"] == 21
    assert (
        "copy" not in M.DEFAULTS["kinds"] and len(M.build()) == PROBLEMS * RENDERINGS
    )  # the arithmetic grid unchanged


def test_copy_rows_read_at_the_month_token(months_readout):
    ctx, h = months_ctx("explore/months_copy_check_qwen38.yaml")
    tok = ctx.tok
    assert len(h.rows) == 12 * 22 * 3
    for r in h.rows:
        item = ctx.items[r.item]
        assert r.read == "month" and r.read_at < -1
        text = item.text
        a = item.meta["anchors"]["month"]
        upto = tok.decode(r.ids[: len(r.ids) + r.read_at + 1])
        assert upto.endswith(text[: a["end"]][-3:]) and not upto.endswith(text[: a["end"] + 1][-3:])
