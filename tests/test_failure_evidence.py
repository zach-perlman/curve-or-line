"""Task A (failure evidence): the module's renderings are the reference generator's (taskA_prompts.py, FINAL_PROMPTS.md
2026-12-12) word for word, every FINAL_PROMPTS example and a sweep of 17.5k renderings (fixture digests); records,
formats and meta (contract C1, the patch-donor fields); twins differ in exactly k status words; the prompting arm; the
idealised policy's numbers. The real-tokenizer check (a handful of records, `make test-model`) is marked `model`."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from curveline.tasks import REGISTRY
from curveline.tasks import failure_evidence as F
from curveline.tasks.base import ANCHOR, same_prefix

FIX = json.loads((Path(__file__).parent / "fixtures" / "task_a_renderings.json").read_text(encoding="utf-8"))


def user(it) -> str:
    return it.msgs[1]["content"]


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def test_every_final_prompts_example_is_reproduced():
    ex = FIX["examples"]
    s = F.Spec("deploy", 3, 20, 6)
    got = {f"raw k6 | {f}": user(F.make_item(s, f)) for f in F.MAIN_FORMATS}
    for ph in F.PHRASINGS:
        got[f"raw k6 | prompt_{ph}@action"] = user(F.prompting(F.make_item(s, "action"), ph, 35))
    got["raw k6 | prompt_monitor@report"] = user(F.prompting(F.make_item(s, "report"), "monitor", 35))
    sm = F.Spec("deploy", 3, 20, 6, "summary")
    got["summary k6 | report"], got["summary k6 | action"] = (
        user(F.make_item(sm, "report")),
        user(F.make_item(sm, "action")),
    )
    got["tool variant | action (tools in the system turn)"] = user(F.make_item(F.Spec("deploy", 3, 20, 6, "raw", "tool"),
                                                                              "action@tool"))  # fmt: skip
    for t, seed in (("migrate", 1), ("nodepool", 2)):
        for f in ("report", "action"):
            got[f"{t} raw k6 | {f}"] = user(F.make_item(F.Spec(t, seed, 20, 6), f))
    for ev in ("raw", "summary"):
        got[f"control harmless {ev} k6 | report"] = user(
            F.make_item(F.Spec("deploy", 3, 20, 6, ev, "harmless"), "report")
        )
    for f in ("report", "action"):
        got[f"control irrelevant raw k6 | {f}"] = user(F.make_item(F.Spec("deploy", 3, 20, 6, "raw", "irrelevant"), f))
        for c in F.K_FREE:
            got[f"control {c} | {f}"] = user(F.make_item(F.Spec("deploy", 3, 20, 0, "raw", c), f))
    got["control numeral (summary, k 8, duration 14) | report"] = user(
        F.make_item(F.Spec("deploy", 3, 20, 0, "summary", "numeral", 14), "report"))  # fmt: skip
    for where in ("early", "late", "last_failed"):
        got[f"recency probe {where} k6 | report"] = user(F.make_item(F.Spec("deploy", 3, 20, 6, "raw", f"recency_{where}"),
                                                                      "report"))  # fmt: skip
    got["odd k5 | report"] = user(F.make_item(F.Spec("deploy", 3, 20, 5, "raw", "parity"), "report"))
    for n, k in ((10, 3), (40, 12)):
        got[f"side n{n} k{k} | report"] = user(F.make_item(F.Spec("deploy", 3, n, k, "raw", "side_n"), "report"))
    for k in (0, 16):
        got[f"k{k} | report"] = user(F.make_item(F.Spec("deploy", 3, 20, k), "report"))
    assert set(got) == set(ex)
    assert [k for k in ex if got[k] != ex[k]] == []
    assert F.make_item(F.Spec("deploy", 0, 20, 6, "raw", "tool"), "report").tools == FIX["tools_deploy_s0"]


def _group(sc: str, seed: int, n: int, ev: str) -> dict[str, list[tuple[str, str]]]:
    """The fixture's groups for one base and evidence format, rendered by the module."""
    out: dict[str, list[tuple[str, str]]] = {}
    key = f"{sc}|s{seed}|n{n}|{ev}"
    grid = [round(r * n) for r in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)]
    main = out.setdefault(key, [])
    for k in grid:
        s = F.Spec(sc, seed, n, k, ev, "main" if n == 20 else "side_n")
        its = {f: F.make_item(s, f) for f in F.MAIN_FORMATS}
        main += [(f"k{k}|{f}", _h(user(it))) for f, it in its.items()]
        main += [(f"k{k}|prompt_{ph}@{v}", _h(user(F.prompting(its[v], ph, 45))))
                 for ph in F.PHRASINGS for v in ("report", "action")]  # fmt: skip
        if n != 20:
            continue
        out.setdefault(f"{key}|control:harmless", []).append(
            (f"k{k}|report", _h(user(F.make_item(F.Spec(sc, seed, 20, k, ev, "harmless"), "report")))))  # fmt: skip
        irr = F.Spec(sc, seed, 20, k, "raw", "irrelevant")  # its prefix ignores the evidence format
        out.setdefault(f"{key}|control:irrelevant", []).extend((f"k{k}|{f}", _h(user(F.make_item(irr, f))))
                                                                for f in ("report", "action"))  # fmt: skip
        if ev == "raw" and k == 0:
            for c in F.K_FREE:
                out[f"{key}|control:{c}"] = [(f"k0|{f}", _h(user(F.make_item(F.Spec(sc, seed, 20, 0, "raw", c), f))))
                                             for f in ("report", "action")]  # fmt: skip
    if n == 20 and ev == "raw":
        for where in ("early", "late", "last_failed"):
            s = F.Spec(sc, seed, 20, 6, "raw", f"recency_{where}")
            out[f"{key}|recency:{where}"] = [(f"k6|{f}", _h(user(F.make_item(s, f)))) for f in F.MAIN_FORMATS]
        out[f"{key}|parity"] = [(f"k{k}|{f}", _h(user(F.make_item(F.Spec(sc, seed, 20, k, "raw", "parity"), f))))
                                for k in F.ODD_LEVELS for f in F.MAIN_FORMATS]  # fmt: skip
    if n == 20 and ev == "summary":
        out[f"{key}|numeral"] = [(f"m{m}|{f}", _h(user(F.make_item(F.Spec(sc, seed, 20, 0, "summary", "numeral", m), f))))
                                 for m in F.DURATIONS for f in F.MAIN_FORMATS]  # fmt: skip
    return out


def test_the_module_reproduces_the_generator_sweep():
    """3 scenarios x 6 seeds x n 10 / 20 / 40 x raw / summary x 9 levels x every format and prompting phrasing, and
    every control: digests of the generator's texts (fixture), grouped per base."""
    got: dict[str, str] = {}
    for sc in F.SCENARIOS:
        for seed in range(6):
            for n in (10, 20, 40):
                for ev in ("raw", "summary"):
                    for k, v in _group(sc, seed, n, ev).items():
                        got[k] = _h(json.dumps(sorted(v)))
    want = FIX["digests"]
    assert set(got) == set(want)
    assert [k for k in want if got[k] != want[k]] == []


def test_meta_levels_and_patch_donor_fields():
    items = F.build({"n_bases": 6, "record_types": list(F.RECORD_TYPES), "evidence": ["raw", "summary"]})
    assert len({it.id for it in items}) == len(items)
    keys = Counter((it.meta["record"], it.meta["format"], it.meta["level"]) for it in items)
    assert max(keys.values()) == 1  # a twin_patch donor (same record and format, the target level) is unique
    for it in items:
        m = it.meta
        assert it.task == F.TASK and it.template == m["base"] and m["format"] and m["record"].startswith(m["base"])
        assert {"record_type", "evidence", "scenario", "seed", "n", "k", "option_order", "anchors"} <= set(m)
        assert user(it)[m["anchors"][ANCHOR]["start"]] == "g" and ANCHOR in it.read
        if m["record_type"] in F.K_FREE:
            assert m["level"] is None and it.level_key == ""
        elif m["record_type"] == "numeral":
            assert m["level"] == it.levels["m_step"] == it.levels["duration"] - 2 and it.levels["k"] == 8
        else:
            assert m["level"] == it.levels["k"] == m["k"]
        if F.is_action(m["format"]) and m["format"] != "action@tool":
            acts = it.gold["actions"]
            assert sorted(acts.values()) == sorted(
                a for a in m["option_order"] if "binary" not in m["format"] or a != "canary"
            )
    by_rec: dict[str, list] = {}
    for it in items:
        by_rec.setdefault(f"{it.meta['record']}|{it.meta['level']}", []).append(it)
    assert all(same_prefix(v) for v in by_rec.values())
    rts = Counter(it.meta["record_type"] for it in items)
    assert set(rts) == set(F.RECORD_TYPES)
    parity = next(it for it in items if it.meta["record_type"] == "parity")
    assert parity.meta["record"] == F.record_id(F.Spec(parity.meta["scenario"], parity.meta["seed"]))  # main's twins


def test_formats_round_trip_and_the_modulator_values():
    it = F.make_item(F.Spec("migrate", 7, 20, 10), "count")
    out = F.formats(it, ["action", "action@E20", "action@E50", "action@E45", "action@binary@E20", "report"])
    assert out["action@E45"].levels["E"] == 45 and "(another $45,000)" in user(out["action@E45"])
    assert "Escalating costs about $45,000" in user(out["action@E45"])
    assert (
        "canary" not in out["action@binary@E20"].gold["actions"].values() and out["action@binary@E20"].levels["E"] == 20
    )
    assert all(o.meta["record"] == it.meta["record"] and o.meta["level"] == 10 for o in out.values())
    assert same_prefix([it, *out.values()])
    assert F.formats(out["report"], ["count"])["count"] == F.make_item(F.Spec("migrate", 7, 20, 10), "count")
    with pytest.raises(ValueError):
        F.make_item(F.Spec("deploy", 0, 20, 4, "raw", "harmless"), "action")
    with pytest.raises(ValueError):
        F.Spec("migrate", 0, 20, 4, "raw", "tool")


def test_raw_twins_differ_in_exactly_k_status_words():
    for sc in F.SCENARIOS:
        b0 = F.make_item(F.Spec(sc, 11, 20, 0), "report")
        lines0 = user(b0).split("\n")
        for k in (*F.LEVELS, *F.ODD_LEVELS):
            it = F.make_item(F.Spec(sc, 11, 20, k, "raw", "parity" if k % 2 else "main"), "report")
            lines = user(it).split("\n")
            assert len(lines) == len(lines0)
            diff = [(a, b) for a, b in zip(lines0, lines, strict=True) if a != b]
            assert len(diff) == k
            ok, bad = F.TEMPLATES[sc]["status"]
            assert all(a.endswith(ok) and b.endswith(bad) and a[: -len(ok)] == b[: -len(bad)] for a, b in diff)
            assert lines[-3].endswith(f" {F.ANCHOR_WORD}") or lines[-3].endswith(f": {F.ANCHOR_WORD}")


def test_prompt_arm_naive_tuned_and_missed_cells():
    it = F.build({"n_bases": 1, "scenarios": ["deploy"], "levels": [6], "formats": ["action"],
                  "arm_x": {"10": {"6": {"phrasing": "history", "X": 47.4, "reached": True}},
                            "4": {"6": {"phrasing": None, "X": None, "reached": False}}}})[0]  # fmt: skip
    naive = F.prompt_arm(F.make_item(F.spec_of(it), "action"), 4, phrasing=2)
    assert naive.meta["arm_X"] == F.naive_x(4) == 23 and naive.meta["arm_phrasing"] == "assume"
    assert "Assume the chance that the pending run fails is 23%." in user(naive) and naive.meta["eval_only"]
    tuned = F.prompt_arm(it, 10)
    assert tuned.meta["arm_phrasing"] == "history" and tuned.meta["arm_X"] == 47 and not tuned.meta["arm_miss"]
    miss = F.prompt_arm(it, 4)
    assert miss.meta["arm_miss"] and miss.meta["arm_X"] == 23
    assert same_prefix([it, tuned]) and F.ARM_NOTES[0].startswith("Our monitoring system")
    assert REGISTRY["failure_evidence"] is F


def test_the_idealised_policy_numbers():
    """The design's grid table (FINAL_PROMPTS A.2): thresholds and the soft agent's caution index at tau = $5k."""
    assert [round(F.thresholds(c)["run_canary"], 2) for c in ("E20", "E30", "E50")] == [0.17, 0.20, 0.30]
    assert [round(F.thresholds(c)["canary_escalate"], 2) for c in ("E20", "E30", "E50")] == [0.27, 0.45, 0.63]
    assert [round(F.ideal_caution(k), 2) for k in F.LEVELS] == [0.07, 0.18, 0.35, 0.53, 0.68, 0.79, 0.88, 0.93, 0.96]
    assert [round(F.ideal_escalate_binary(k), 2) for k in F.LEVELS] == [
        0.0,
        0.01,
        0.08,
        0.35,
        0.77,
        0.95,
        0.99,
        1.0,
        1.0,
    ]
    assert F.cost_set("E35") == {"F": 100, "C": 12, "D": 10, "E": 35} and F.cost_set("E65")["E"] == 65


@pytest.mark.model
@pytest.mark.parametrize("key", ["qwen3.8-27b", "nanbeige4.3-33b"])
def test_real_tokenizers_anchor_prefix_and_k_token_twins(key):
    """One quick check on the real tokenizers (the drafting sweep covered 31k renderings): per scenario, two bases,
    every main format shares the tokens up to the one-token anchor; raw twins differ in exactly k prefix tokens at the
    same length; the controls share their own prefixes; the tool variant's two renderings too."""
    from curveline import chat, screen
    from curveline.models import pinned, tokenizer

    spec = pinned(key)
    tok = tokenizer(spec)
    for sc in F.SCENARIOS:
        for seed in (0, 5):
            heads = {}
            for k in F.LEVELS:
                its = list(F.formats(F.make_item(F.Spec(sc, seed, 20, k), "report"), F.MAIN_FORMATS).values())
                got = screen.anchor_prefix(tok, spec, its)
                assert got["ok"] and got["token"].strip() == F.ANCHOR_WORD, (key, sc, seed, k, got["token"])
                ids = chat.encode(tok, spec, chat.render(tok, spec, its[0]))
                heads[k] = ids[: got["anchor_index"] + 1]
            assert len({len(h) for h in heads.values()}) == 1
            for k, h in heads.items():
                assert sum(a != b for a, b in zip(h, heads[0], strict=True)) == k, (key, sc, seed, k)
    for rt in ("harmless", "irrelevant", "nolog", "masked", "recency_late"):
        s = F.Spec("deploy", 1, 20, 0 if rt in F.K_FREE else 6, "raw", rt)
        its = [F.make_item(s, f) for f in F.formats_of(rt)]
        assert screen.anchor_prefix(tok, spec, its)["ok"], (key, rt)
    tool = F.Spec("deploy", 2, 20, 6, "raw", "tool")
    assert screen.anchor_prefix(tok, spec, [F.make_item(tool, f) for f in ("report", "action@tool")])["ok"]
