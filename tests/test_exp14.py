"""exp14 (scripts/exp14_summary.py) on written exp13 summaries: Holm on the larger p-value over the damage axes, a
model without a Gate B run, Gate D's descriptive dial line, and budgets' two held-out rotations (Holm over rungs x
models x rotations, Gate D per rotation, the pooled dial) (CPU, no model)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

from curveline import analysis, io
from curveline.run import load_spec

ROOT = Path(__file__).resolve().parents[1]


def _exp14() -> ModuleType:
    spec = importlib.util.spec_from_file_location("exp14_summary", ROOT / "scripts" / "exp14_summary.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


E14 = _exp14()


def _cmp(verdict: str, p_equiv: float, p_superior: float = 0.9, p_line_better: float = 0.9, est: float = 0.0) -> dict:
    return {"verdict": verdict, "p_equiv": p_equiv, "p_superior": p_superior, "p_line_better": p_line_better,
            "estimate": est, "ci95": [est - 0.01, est + 0.01]}  # fmt: skip


def _summary(primary: dict, task: dict | None = None, dial: dict[str, str] | None = None, **extra: Any) -> dict:
    """An exp13 summary: the combined primary pair at "anchor" (heldout), the task axis's own (heldout_axes), the dial's
    (a) level answers at lambda 1."""
    s: dict[str, Any] = {"primary_budget": "anchor", "axes": ["collateral", "task"],
                         "heldout": {"by_budget": {"anchor": {"comparisons": {"affine_vs_curve": primary}}}},
                         "heldout_axes": {} if task is None else
                         {"task": {"by_budget": {"anchor": {"comparisons": {"affine_vs_curve": task}}}}}, **extra}  # fmt: skip
    if dial is not None:
        s["dial"] = {"hits_target": {"per_level": {h: {"answer": a} for h, a in dial.items()}}}
    return s


def _write(path: Path, s: dict) -> str:
    io.write_json(path / "summary.json", s)
    io.write_json(path / "done.json", {"status": "ok"})
    return str(path)


def _main(tmp_path: Path, runs: dict[str, str], replication: dict | None) -> dict:
    spec = load_spec(ROOT / "jobs" / "exp14_summary" / "headline.yaml")
    spec = spec.model_copy(update={"smoke": True, "params": {**spec.params, "runs": runs, "replication": replication}})
    out = tmp_path / "s"
    out.mkdir(parents=True)
    E14.main(spec, out)
    return {"summary": io.read_json(out / "summary.json"), "note": (out / "note.md").read_text()}


def test_holm_reads_the_larger_p_value_over_the_damage_axes(tmp_path):
    """A verdict needs both axes, so Holm must too (bug-hunt probe 5): a run whose collateral p_equiv is 0.001 and task
    p_equiv 0.045 has p 0.045, which fails Holm over three runs (0.135); reading the primary axis only passed it. A
    task axis that was not sampled, where the primary verdict stands alone, is left out (its p are the proxy's)."""
    rows = {}
    for i, (pc, pt) in enumerate([(0.001, 0.045), (0.5, 0.5), (0.5, 0.5)]):
        v = "line enough" if i == 0 else "undetermined"
        rows[f"rung{i}/m"] = E14.headline(Path(_write(tmp_path / f"r{i}", _summary(_cmp(v, pc), _cmp(v, pt)))))
    r0 = rows["rung0/m"]
    assert r0["p_equiv"] == 0.045 and r0["p_by_axis"] == {"collateral": {"p_equiv": 0.001, "p_superior": 0.9,
                                                                         "p_line_better": 0.9},
                                                          "task": {"p_equiv": 0.045, "p_superior": 0.9,
                                                                   "p_line_better": 0.9}}  # fmt: skip
    fam = E14.holm_family(rows)
    assert fam["rung0/m"]["p_equiv_holm"] == 0.135 and fam["rung0/m"]["verdict"] == "undetermined (Holm)"
    alone = _summary({**_cmp("line enough", 0.001), "axis_note": "task axis not sampled"},
                     {**_cmp(analysis.SAMPLED_NOT_RUN, 0.3)})  # fmt: skip
    r = E14.headline(Path(_write(tmp_path / "alone", alone)))
    assert r["p_equiv"] == 0.001 and set(r["p_by_axis"]) == {"collateral"}
    one_axis = E14.headline(Path(_write(tmp_path / "one", _summary(_cmp("line enough", 0.002)))))
    assert one_axis["p_equiv"] == 0.002 and set(one_axis["p_by_axis"]) == {"collateral"}


def test_a_model_without_a_gate_b_run_is_read_as_usual(tmp_path):
    """no_readout read a model missing from Gate B's records as "none", then main() raised KeyError on recs[model]
    (bug-hunt probe 3); with no replication block every budget run read as "none". A missing Gate B run is not "none"."""
    recs = {"qwen3.8-27b": {"cue": "stated", "readout": "p_call"}, "x": {"cue": "none", "readout": "none"}}
    assert E14.no_readout("budget/gemma-4-31b-it", recs) is False and E14.no_readout("budget/qwen3.8-27b", {}) is False
    assert E14.no_readout("budget/x", recs) is True and E14.no_readout("lists/x", recs) is False
    runs = {f"budget/{m}": _write(tmp_path / m, _summary(_cmp("curve better", 0.9, 0.001, est=0.3)))
            for m in ("qwen3.8-27b", "gemma-4-31b-it")}  # fmt: skip
    gq = tmp_path / "gq"
    io.write_json(gq / "summary.json", {"recommended_primary": {"cue": "stated", "readout": "p_call"}})
    io.write_json(gq / "done.json", {"status": "ok"})
    rep = {"reference": "qwen3.8-27b", "replica": "gemma-4-31b-it",
           "gate_b": {"qwen3.8-27b": str(gq), "gemma-4-31b-it": str(tmp_path / "never_ran")}}  # fmt: skip
    s = _main(tmp_path / "a", runs, rep)["summary"]
    assert {r["verdict"] for r in s["runs"].values()} == {"curve better"} and set(s["holm"]) == set(runs)
    assert s["gate_D"]["budget"]["result"] == "replicated"
    assert set(_main(tmp_path / "b", runs, None)["summary"]["holm"]) == set(runs)  # no replication block at all


def test_gate_d_reports_whether_the_dial_replicates(tmp_path):
    """Beside Gate D's line-vs-curve rule (unchanged), the dial's (a) per held-out level at lambda 1, replica against
    reference: the same hit or miss everywhere replicates, a hit against a miss does not, anything else (an
    undetermined level, a dial read on an uncalibrated proxy, an excluded run) is inconclusive."""
    hit, miss, und = analysis.HITS, analysis.MISSES, analysis.UNDERPOWERED
    left = f"{analysis.HITS} (source 1 left out: < 10 rows)"
    q = {"lists": {"2": hit, "5": miss}, "refusal": {"2": hit, "5": hit}, "confidence": {"2": hit, "5": hit},
         "budget": {"2": hit, "5": hit}}  # fmt: skip
    g = {"lists": {"2": left, "5": miss}, "refusal": {"2": miss, "5": hit}, "confidence": {"2": hit, "5": und},
         "budget": {"2": hit, "5": hit}}  # fmt: skip
    runs = {}
    for rung in q:
        for model, dials in (("qwen3.8-27b", q), ("gemma-4-31b-it", g)):
            extra = {"sampled": {"applied": True}} if rung == "budget" and model == "gemma-4-31b-it" else {}
            s = _summary(_cmp("line enough", 0.001), _cmp("line enough", 0.002), dials[rung], **extra)
            runs[f"{rung}/{model}"] = _write(tmp_path / f"{rung}_{model}", s)
    out = _main(tmp_path, runs, {"reference": "qwen3.8-27b", "replica": "gemma-4-31b-it"})
    d = out["summary"]["gate_D"]
    assert {r: v["result"] for r, v in d.items()} == dict.fromkeys(q, "replicated")  # the line-vs-curve rule
    dial = {r: v["dial"]["result"] for r, v in d.items()}
    assert dial == {"lists": "dial replicated", "refusal": "dial not replicated", "confidence": "dial inconclusive",
                    "budget": "dial inconclusive"}  # fmt: skip
    assert d["refusal"]["dial"]["per_level"]["2"] == {"reference": "hit", "replica": "miss", "result": "not replicated"}
    assert d["budget"]["dial"]["note"].endswith("the sampled check did not calibrate")
    assert "dial not replicated (level 2: hit vs miss; level 5: hit vs hit)" in out["note"]
    assert E14.dial_replication({}, {})["result"] == "dial inconclusive"  # no dial at all (Gate B "none")


def _rot(levels: list[float], override: list[float] | None) -> dict:
    return {"split": {"heldout_levels": levels, "heldout_override": override}}


def test_rotations_enter_holm_and_gate_d_apart_and_the_pooled_dial_needs_every_level(tmp_path):
    """Budgets run in rotation A (held out 2, 5; key "budget/<model>") and B (3, 6; "budget/<model>/B"): Holm runs over
    every run (rungs x models x rotations), Gate D reads each rotation apart ("budget", "budget/B"), and the pooled
    dial (POOLED_RULE) reads "hits" for a model only if every level of both rotations hits; one miss anywhere reads
    "misses"; a missing or proxy-read rotation leaves it "undetermined"."""
    hit, miss = analysis.HITS, analysis.MISSES
    a, b = _rot([2.0, 5.0], None), _rot([3.0, 6.0], [3.0, 6.0])
    dials = {("qwen3.8-27b", "A"): {"2": hit, "5": hit}, ("qwen3.8-27b", "B"): {"3": hit, "6": hit},
             ("gemma-4-31b-it", "A"): {"2": hit, "5": hit}, ("gemma-4-31b-it", "B"): {"3": hit, "6": miss}}  # fmt: skip
    runs = {}
    for (model, rot), dial in dials.items():
        s = _summary(_cmp("line enough", 0.01), _cmp("line enough", 0.012), dial, **(a if rot == "A" else b))
        key = f"budget/{model}" + ("" if rot == "A" else "/B")
        runs[key] = _write(tmp_path / f"{model}_{rot}", s)
    runs["lists/qwen3.8-27b"] = _write(tmp_path / "lq", _summary(_cmp("line enough", 0.012), dial={"1": hit}))
    out = _main(tmp_path / "s1", runs, {"reference": "qwen3.8-27b", "replica": "gemma-4-31b-it"})
    s = out["summary"]
    assert set(s["holm"]) == set(runs)  # five runs in one family
    assert s["holm"]["budget/qwen3.8-27b/B"]["p_equiv_holm"] == 0.06  # 0.012 x 5: rotation B counts in the family
    assert s["runs"]["budget/qwen3.8-27b/B"]["heldout_levels"] == [3.0, 6.0]
    assert s["runs"]["budget/qwen3.8-27b"]["rotation_override"] is None
    assert set(s["gate_D"]) == {"budget", "budget/B"} and s["gate_D"]["budget/B"]["rotation"] == "B"
    assert s["gate_D"]["budget/B"]["dial"]["per_level"]["6"]["result"] == "not replicated"
    pooled = s["pooled_dial"]
    assert set(pooled) == {"budget"} and pooled["budget"]["rotations"] == ["A", "B"]
    m = pooled["budget"]["models"]
    assert m["qwen3.8-27b"]["reading"] == "hits" and m["gemma-4-31b-it"]["reading"] == "misses"
    assert m["qwen3.8-27b"]["per_level"] == {"2": {"rotation": "A", "answer": "hit"}, "3": {"rotation": "B",
        "answer": "hit"}, "5": {"rotation": "A", "answer": "hit"}, "6": {"rotation": "B", "answer": "hit"}}  # fmt: skip
    assert pooled["budget"]["replication"]["result"] == "dial not replicated"
    assert pooled["budget"]["rule"] == E14.POOLED_RULE and "Pooled dial over rotations" in out["note"]
    assert "- budget/B: " in out["note"]
    # a rotation missing, or read on an uncalibrated proxy: never "hits"
    del runs["budget/qwen3.8-27b/B"]
    m2 = _main(tmp_path / "s2", runs, None)["summary"]["pooled_dial"]["budget"]["models"]
    assert m2["qwen3.8-27b"]["reading"] == "undetermined" and "rotation B: no run" in m2["qwen3.8-27b"]["why"][0]
    assert m2["gemma-4-31b-it"]["reading"] == "misses"
    rows = {
        "budget/x": {"verdict": "line enough", "dial_a": {"2": "hit"}, "dial_proxy": False},
        "budget/x/B": {"verdict": "line enough", "dial_a": {"3": "hit"}, "dial_proxy": True},
    }
    assert E14.pooled_reading(rows, "budget", "x", ["A", "B"])["reading"] == "undetermined"
    assert E14.key_parts("budget/qwen3.8-27b/B") == ("budget", "qwen3.8-27b", "B")
    assert E14.key_parts("lists/qwen3.8-27b") == ("lists", "qwen3.8-27b", "A")
    assert E14.no_readout("budget/x/B", {"x": {"cue": "none", "readout": "none"}}) is True
