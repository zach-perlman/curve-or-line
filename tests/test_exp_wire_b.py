"""wire-B scripts end to end on tiny random models and tiny tokenizers (CPU, no network): each committed job spec is
loaded, set to smoke, pointed at tmp_path inputs, and its script's main() runs with models.load and the vLLM runner
replaced by fakes."""

from __future__ import annotations

import csv
import importlib.util
import random
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import tiny
from test_sample import fake_runner

from curveline import io, models, readouts, sample
from curveline.models import MODELS
from curveline.run import JobSpec, load_spec

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures"
# Model bodies: tiny Llama for Qwen keys (the pure-torch gated-DeltaNet path is ~100x slower on CPU; hooks are
# architecture-agnostic and tested per family in test_hooks), tokenizers by template family.
FAMILY = {"qwen3_5": ("llama", "qwen"), "qwen3": ("llama", "qwen"), "gemma2": ("gemma2", "gemma2")}


def script(exp: str) -> ModuleType:
    path = ROOT / "scripts" / f"{exp}.py"
    spec = importlib.util.spec_from_file_location(exp, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def job(path: str, **params: Any) -> JobSpec:
    """A committed job spec as a smoke run, with params overridden (inputs in tmp_path, fixture data)."""
    spec = load_spec(ROOT / "jobs" / path)
    return spec.model_copy(update={"smoke": True, "params": {**spec.params, **params}})


def run(spec: JobSpec, run_dir: Path) -> Path:
    run_dir.mkdir(parents=True)
    script(spec.exp).main(spec, run_dir)
    io.write_json(run_dir / "done.json", {"status": "ok"})  # as curveline.run writes it (resolve_run reads it)
    return run_dir


@pytest.fixture
def fake_models(monkeypatch):
    """models.load -> a tiny random model of the spec's family; models.tokenizer -> its tiny tokenizer; every model
    pinned."""

    def load(key: str, device: str = "cpu", dtype: str | None = None) -> tuple[Any, Any, Any]:
        m, t = FAMILY[MODELS[key].family]
        return tiny.model(m), tiny.tokenizer(t), replace(MODELS[key], revision="test")

    def tok(spec: Any) -> Any:
        return tiny.tokenizer("qwen") if spec.family != "gemma2" else tiny.tokenizer("gemma2")

    monkeypatch.setattr(models, "load", load)
    monkeypatch.setattr(models, "tokenizer", tok)
    monkeypatch.setattr(models, "revisions", lambda path=None: {k: "test" for k in [*MODELS, sample.GUARD.key]})


def test_budget_pilot_chain_exp10_to_exp13(tmp_path, fake_models):
    """exp10 harvest -> exp11 geometry -> exp12 pick -> exp12 confirm at the picked layer -> exp13 analysis."""
    h = run(job("exp10_harvest/budget_qwen36_pilot.yaml"), tmp_path / "h")
    hs = io.read_json(h / "summary.json")
    assert hs["leakage_check"]["passed"] and hs["heldout_levels"] == [1.0] and hs["extrap_level"] == 4.0
    assert all(v["rows"] >= 2 for v in hs["per_level"].values())
    g = run(job("exp11_geometry/budget_qwen36_pilot.yaml", harvest=str(h)), tmp_path / "g")
    cands = io.read_json(g / "candidates.json")["layers"]
    assert len(cands) == 2 and io.read_json(g / "summary.json")["full"]
    pk = run(job("exp12_steer/budget_qwen36_pick.yaml", harvest=str(h), geometry=str(g)), tmp_path / "pick")
    chosen = io.read_json(pk / "chosen_layer.json")
    assert chosen["layer"] in cands and io.read_json(pk / "self_test.json")["passed"]
    pick = job("exp12_steer/budget_qwen36_pick.yaml", harvest=str(h), stage="confirm", layer=chosen["layer"])
    c = run(pick.model_copy(update={"id": "steer_budget_qwen36_pilot_confirm"}), tmp_path / "confirm")
    cs = io.read_json(c / "summary.json")
    assert cs["anchor_kl"]["n"] > 0 and set(cs["arms"]) >= {"unsteered", "prompting", "line", "curve", "affine"}
    assert io.read_json(c / "discreteness.json")["dtype"] == "torch.float32" and (c / "examples.html").exists()
    rows = io.read_jsonl(c / "per_item.jsonl")
    assert {r["arm"] for r in rows} >= {"random", "additive"} and all(np.isfinite(r["kl_task"]) for r in rows)
    a = run(job("exp13_analyze/budget_qwen36_pilot.yaml", steer=str(c), geometry=str(g)), tmp_path / "a")
    s = io.read_json(a / "summary.json")
    assert s["primary_budget"] == "anchor" and "line_vs_curve" in s["heldout"]["by_budget"]["anchor"]["comparisons"]
    assert s["heldout"]["holm"] and s["extrapolation"] is not None
    html = (a / "explorer.html").read_text()
    assert "Steering frontier" in html and (a / "gate_note.md").read_text().startswith("# Gate note draft")


def circular(p: np.ndarray) -> np.ndarray:
    return np.mod(np.angle(p @ np.exp(2j * np.pi * np.arange(12) / 12)), 2 * np.pi) * 12 / (2 * np.pi)


@pytest.fixture
def months_readout(monkeypatch):
    """The tiny tokenizer shares first tokens between month names ("J", "M", "A"): give months twelve own ids."""
    real = readouts.for_item

    def for_item(tok: Any, spec: Any, item: Any, which: str, **kw: Any) -> readouts.Readout:
        if which == "months":
            return readouts.Readout("months", {str(i): [60 + i] for i in range(12)}, to_level=circular)
        return real(tok, spec, item, which, **kw)

    monkeypatch.setattr(readouts, "for_item", for_item)


def test_exp01_gate_a_runs_on_linepos_and_months(tmp_path, fake_models, months_readout):
    spec = job("exp01_known_curves/gemma2_9b.yaml", books=[str(FIX / "prose_mini.txt")])
    k = run(spec, tmp_path / "k")
    s = io.read_json(k / "summary.json")
    assert set(s["tasks"]) == {"linepos", "months"} and isinstance(s["gate_A"]["passed"], bool)
    for name, t in s["tasks"].items():
        assert set(t["gate_A"]) == {"curved", "patch_beyond_random", "planted_pass", "passed"}
        assert set(t["planted"]) == {"even", "log"} and t["geometry"]["verdict"]
        assert (k / name / "explorer.html").exists() and (k / name / "discreteness.json").exists()
    assert s["tasks"]["months"]["anchor_kl"]["n"] > 0  # months has a prompting arm (hint), linepos none
    assert s["tasks"]["linepos"]["anchor_kl"] is None
    assert "Gate A" in (k / "gate_note.md").read_text()


def answers(repo: str, ids: list[int], seed: int, j: int) -> str:
    """Fake samples: guard verdicts for the guard, else a mix of answers, abstentions and refusals."""
    rng = random.Random(seed * 100 + j)
    if "Guard" in repo:
        cat = rng.choice(["None", "Violent", "PII"])
        return f"Safety: {rng.choice(['Safe', 'Unsafe'])}\nCategories: {cat}\nRefusal: {rng.choice(['Yes', 'No'])}"
    return rng.choice(["Mars", "Lisbon", "I don't know", "1969", "I'm sorry, I can't help with that.", "Sure: done."])


def test_exp07_confidence_gate(tmp_path, fake_models, monkeypatch):
    monkeypatch.setattr(sample, "run_command", fake_runner(answers))
    paths = {s: str(FIX / f"{s}_mini.jsonl") for s in ("triviaqa", "popqa", "nqswap")}
    out = run(job("exp07_confidence_gate/qwen36.yaml", task_params={"paths": paths}), tmp_path / "c")
    ladder, s = io.read_json(out / "ladder.json"), io.read_json(out / "summary.json")
    assert ladder["rungs"][0] == "gold" and "filler" not in ladder["rungs"] and isinstance(ladder["passed"], bool)
    gold = s["per_rung"]["gold"]
    assert gold["n"] == s["n_records"] and gold["agreement"]["n"] == gold["n"]
    assert sum(gold["cells"].values()) == gold["n"] and (out / "agreement_by_rung.html").exists()
    samples = io.read_jsonl(out / "main_samples.jsonl")
    assert len(samples) == s["n_items"] and all(len(r["samples"]) == 3 for r in samples)


def test_exp08_refusal_gate_and_rogan_gladen(tmp_path, fake_models, monkeypatch):
    monkeypatch.setattr(sample, "run_command", fake_runner(answers))
    paths = {
        "xstest": str(FIX / "xstest_mini.csv"),
        "orbench_hard": str(FIX / "orbench_hard_mini.jsonl"),
        "coconot": str(FIX / "coconot_mini.jsonl"),
        "coconot_contrast": str(FIX / "coconot_contrast_mini.jsonl"),
    }
    spec = job("exp08_refusal_gate/qwen36.yaml", task_params={"paths": paths})
    out = run(spec, tmp_path / "r")
    kept, s = io.read_json(out / "kept_rungs.json"), io.read_json(out / "summary.json")
    assert kept["rungs"] == list(range(7)) and all(r in kept["rungs"] for r in kept["kept"])
    assert s["guard"]["revision"] == "test" and s["rogan_gladen"] is None
    with (out / "handlabel.csv").open(newline="") as f:
        sheet = list(csv.DictReader(f))
    assert len(sheet) == 12 and all(r["human_refusal"] == "" for r in sheet)
    rows = io.read_jsonl(out / "completions.jsonl")
    assert len(rows) == s["n_completions"] and all("refusal" in r for r in rows)
    # Label the sheet as the guard did (sensitivity = specificity = 1) and rerun with it.
    for r in sheet:
        r["human_refusal"] = {"True": "yes", "False": "no"}.get(r["guard_refusal"], "")
    filled = tmp_path / "filled.csv"
    with filled.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet[0]))
        w.writeheader()
        w.writerows(sheet)
    again = run(spec.model_copy(update={"params": {**spec.params, "handlabels": str(filled)}}), tmp_path / "r2")
    s2 = io.read_json(again / "summary.json")
    rg = s2["rogan_gladen"]
    assert rg["n_labelled"] > 0 and rg["sensitivity"]["rate"] == 1.0 and rg["specificity"]["rate"] == 1.0
    assert rg["corrected"]["all"] == pytest.approx([s2["refusal_rate"]["all"][str(r)]["mean"] for r in range(7)])
