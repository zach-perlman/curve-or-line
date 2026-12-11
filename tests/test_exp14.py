"""exp14 (scripts/exp14_summary.py) on written exp13 summaries: a model without a Gate B run (CPU, no model)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

from curveline import io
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


def test_a_model_without_a_gate_b_run_is_read_as_usual(tmp_path):
    """no_readout read a model missing from Gate B's records as "none", then main() raised KeyError on recs[model]
    (bug-hunt probe 3); with no replication block every budget run read as "none". A missing Gate B run is not "none"."""
    recs = {"qwen3.6-27b": {"cue": "stated", "readout": "p_call"}, "x": {"cue": "none", "readout": "none"}}
    assert E14.no_readout("budget/gemma-4-31b-it", recs) is False and E14.no_readout("budget/qwen3.6-27b", {}) is False
    assert E14.no_readout("budget/x", recs) is True and E14.no_readout("lists/x", recs) is False
    runs = {f"budget/{m}": _write(tmp_path / m, _summary(_cmp("curve better", 0.9, 0.001, est=0.3)))
            for m in ("qwen3.6-27b", "gemma-4-31b-it")}  # fmt: skip
    gq = tmp_path / "gq"
    io.write_json(gq / "summary.json", {"recommended_primary": {"cue": "stated", "readout": "p_call"}})
    io.write_json(gq / "done.json", {"status": "ok"})
    rep = {"reference": "qwen3.6-27b", "replica": "gemma-4-31b-it",
           "gate_b": {"qwen3.6-27b": str(gq), "gemma-4-31b-it": str(tmp_path / "never_ran")}}  # fmt: skip
    s = _main(tmp_path / "a", runs, rep)["summary"]
    assert {r["verdict"] for r in s["runs"].values()} == {"curve better"} and set(s["holm"]) == set(runs)
    assert s["gate_D"]["budget"]["result"] == "replicated"
    assert set(_main(tmp_path / "b", runs, None)["summary"]["holm"]) == set(runs)  # no replication block at all
