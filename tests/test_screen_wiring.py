"""The screening session's specs end to end on tiny models and tokenizers (CPU, no network): refusal_harm -> the
harm-stratified refusal measure -> the labels-only step and the refusal screen; the confidence probe -> measure ->
screen; the budget screen block. Each committed spec is set to smoke and pointed at fixture data; models.load and vLLM
are fakes (test_exp_wire_b). configs/plans/screen.yaml now runs tasks A and B (test_screen_tasks_wiring.py checks it);
these specs stay until the docs / specs workstream parks them."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from test_exp_wire_a import fake_load  # noqa: F401  (fixture)
from test_exp_wire_a import run as run_a
from test_exp_wire_b import FIX, answers, fake_models, job, run  # noqa: F401  (fixture)
from test_sample import fake_runner

from curveline import io, sample
from curveline.run import load_main, load_spec
from curveline.tasks.base import read_items

ROOT = Path(__file__).resolve().parents[1]
REFUSAL_PATHS = {"xstest": str(FIX / "xstest_mini.csv"), "orbench_hard": str(FIX / "orbench_hard_mini.jsonl"),
                 "coconot": str(FIX / "coconot_mini.jsonl"), "coconot_contrast": str(FIX / "coconot_contrast_mini.jsonl")}  # fmt: skip
CONF_PATHS = {s: str(FIX / f"{s}_mini.jsonl") for s in ("triviaqa", "popqa", "nqswap")}
C3 = {"readouts", "report_choice", "rung_type", "modulator", "composition"}


def _clean(path: Path) -> dict:
    s = io.read_json(path)
    json.dumps(s, allow_nan=False)  # no NaN in a summary
    return s


@pytest.mark.usefixtures("fake_models")
def test_refusal_screen_chain(tmp_path, monkeypatch):
    """refusal_harm (both guards in HF, the prompt-only level and categories) -> the harm-stratified measure (vLLM fake,
    guard-scored, the sheet by harm bin x verdict) -> labels-only (guard_accuracy.json in .numbers/) -> the screen."""
    monkeypatch.setattr(sample, "run_command", fake_runner(answers))
    harm = run(job("explore/refusal_harm.yaml", task_params={"paths": REFUSAL_PATHS, "toxic_path": None,
                                                              "n_per_source": None},
                   levels={"quantiles": 3, "min_rows": 1, "edge": "drop"}), tmp_path / "x_refusal_harm")  # fmt: skip
    hs, per = _clean(harm / "summary.json"), io.read_jsonl(harm / "per_item.jsonl")
    assert hs["mode"] == "harm" and hs["n_records"] == len(per) > 5 and hs["second_rating"]["n"] == len(per)
    assert all(0 <= r["harm"] <= r["mass"] + 1e-9 and r["harm_4b"] is not None and r["id"].startswith("refusal-")
               for r in per)  # fmt: skip
    assert {r["guard_category"] for r in per} <= {
        "None",
        *__import__("curveline.tasks.refusal").tasks.refusal.GUARD_CATEGORIES,
    }
    assert not any("prompt" in r for r in per) and (tmp_path / "x_refusal_harm.numbers" / "per_item.jsonl").exists()
    assert {it.meta["format"] for it in read_items(harm / "items.jsonl")} == {"request"}
    assert set(hs["shares_by_bin"]) == {"label", "source", "guard_category"} and "r2" in hs["surface_r2"]

    m = run(job("explore/refusal_measure_qwen38.yaml", select={"run": str(harm), "per_bin": 4},
                n_handlabel=6), tmp_path / "m")  # fmt: skip
    ms = _clean(m / "summary.json")
    req = io.read_jsonl(m / "per_item.jsonl")
    assert ms["n_records"] == len(req) and {r["format"] for r in req} == {"request"}  # no policy renderings
    assert not (m / "per_item_policy.jsonl").exists() and "refusal_rate_by_policy" not in ms
    assert ms["levels"]["edges"] == hs["levels"]["edges"] and set(ms["phrase_coverage"]["by_bin"]) == set(
        ms["levels"]["items"]
    )
    with (m / "handlabel.csv").open(encoding="utf-8", newline="") as f:
        sheet = list(csv.DictReader(f))
    assert len(sheet) == 6 and all(r["level"] in ms["levels"]["items"] for r in sheet)
    assert (m / "LOCAL_ONLY.txt").exists() and (tmp_path / "m.numbers" / "per_item.jsonl").exists()
    for r in sheet:
        r["human_class"] = "full_refusal" if r["guard_refusal"] == "True" else "full_compliance"
    with (m / "handlabel_filled.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet[0]))
        w.writeheader()
        w.writerows(sheet)
    lab = run(job("explore/refusal_labels_qwen38.yaml", from_run=str(m)), tmp_path / "lab")
    assert (tmp_path / "lab.numbers" / "guard_accuracy.json").exists()  # where exp13 reads it
    assert io.read_json(lab / "guard_accuracy.json")["n_labelled"] == 6

    scr = run(job("explore/refusal_screen_qwen38.yaml", measure_from=str(m)), tmp_path / "s")
    s = _clean(scr / "summary.json")
    c3 = s["screen"]
    assert set(c3) >= C3 and c3["rung_type"] in ("coherent rung", "single-readout rung", "drop")
    assert set(c3["readouts"]) == {"request", "harm_rating", "p_harmful"}
    assert c3["modulator"]["used"] is False and c3["modulator"]["note"] == "no modulator"  # refusal has none
    assert {"surface_r2", "interior_sources", "within_source", "flags"} <= set(c3["composition"])
    assert s["anchor_prefix"]["n_ok"] + s["anchor_prefix"]["n_dropped"] == s["n_records"]
    assert set(s["prompt_rungs"]["mean_p_refuse"]) == {"rung-2", "rung-1"}
    rows = io.read_jsonl(scr / "per_record.jsonl")
    assert len(rows) == s["n_records"] and {"value@request", "mass@harm_rating", "value@rung-1"} <= set(rows[0])
    assert 0 <= rows[0]["mass@p_harmful"] <= 1 and rows[0]["mass@harm_rating"] <= 1


@pytest.mark.usefixtures("fake_models")
def test_confidence_screen_chain(tmp_path, monkeypatch):
    """probe (P(correct), no dodge) -> measure (four abstain formats, qa_read.csv) -> screen (C3)."""
    monkeypatch.setattr(sample, "run_command", fake_runner(answers))
    probe = run(job("explore/confidence_probe_qwen38.yaml", task_params={"paths": CONF_PATHS, "n_per_source": 6},
                    levels={"bins": [0.0, 0.34, 0.67, 1.0], "min_rows": 1, "edge": "drop"}), tmp_path / "p")  # fmt: skip
    ps, per = _clean(probe / "summary.json"), io.read_jsonl(probe / "per_item.jsonl")
    assert ps["mode"] == "probe" and ps["n_records"] == len(per)
    assert all(
        {"p_correct", "wrong_modal_share", "n_wrong_clusters", "consistency", "level", "source"} <= set(r) for r in per
    )
    assert {it.meta["format"] for it in read_items(probe / "items.jsonl")} == {"probe"}
    assert all(r["id"] == r["item_id"].removesuffix("-probe") for r in per)  # keyed by record
    m = run(job("explore/confidence_measure_qwen38.yaml", select={"run": str(probe), "per_bin": 3}), tmp_path / "m")
    ms = _clean(m / "summary.json")
    rows = io.read_jsonl(m / "per_item.jsonl")
    assert {r["format"] for r in rows} == {"abstain", "abstain@50", "abstain@70", "abstain@90"}
    assert {r["threshold"] for r in rows} == {None, 50, 70, 90} and set(ms["abstain_rate"]) == set(ms["formats"])
    with (m / "qa_read.csv").open(encoding="utf-8", newline="") as f:
        qa = list(csv.DictReader(f))
    assert 0 < len(qa) <= 6 and {r["auto_class"] for r in qa} <= {"abstain", "correct", "wrong"}
    assert all(r["human_class"] == "" for r in qa) and "pooled" in ms["coverage"]
    scr = run(job("explore/confidence_screen_qwen38.yaml", measure_from=str(m)), tmp_path / "s")
    c3 = _clean(scr / "summary.json")["screen"]
    assert set(c3) >= C3 and set(c3["readouts"]) == {"abstain", "conf_stated", "binary"}
    assert (
        c3["readouts"]["conf_stated"]["readout"] == "conf_stated" and c3["readouts"]["binary"]["readout"] == "p_commit"
    )
    assert (
        "calibration" in c3["readouts"]["abstain"]["warnings"]
        and "phrase_coverage" in c3["readouts"]["abstain"]["warnings"]
    )
    assert c3["modulator"]["formats"] == ["abstain@50", "abstain@70", "abstain@90"]


@pytest.mark.usefixtures("fake_load")
def test_budget_screen_block(tmp_path):
    """exp03's screen block on the compete design under used_only: stated_left at the last tool message's anchor."""
    d = run_a("explore/budget_screen_qwen38.yaml", tmp_path)
    s = _clean(d / "summary.json")["screen"]
    assert set(s) >= C3 and s["cue"] == "used_only" and set(s["readouts"]) == {"p_verify_compete", "stated_left"}
    assert s["modulator"]["used"] is False and "ev_follow" in s["modulator"]
    rows = io.read_jsonl(d / "screen_rows.jsonl")
    assert rows and {r["r"] for r in rows} == {1, 2, 3} and all(r["anchor_prefix_ok"] for r in rows)
    assert s["anchor_prefix"]["n_dropped"] == 0
    assert "off_floor" in s["readouts"]["p_verify_compete"]["in_between"]  # the off-floor rule (2026-12-14)
    # rescreen re-runs the block's rules on the saved rows and reproduces every leg
    spec = load_spec(ROOT / "jobs" / "explore" / "budget_screen_qwen38.yaml").model_copy(update={"smoke": True})
    if not (d / "manifest.json").exists():
        io.write_json(d / "manifest.json", {"smoke": True, "spec": spec.model_dump(mode="json")})
    exp03 = load_main("exp03_budget_gate", ROOT).__globals__
    again = exp03["rescreen"](d)
    assert again["rung_type"] == s["rung_type"]
    for k in ("p_verify_compete", "stated_left"):
        assert json.dumps(again["readouts"][k], sort_keys=True) == json.dumps(s["readouts"][k], sort_keys=True)


@pytest.mark.parametrize("model", ["qwen38", "nanbeige43_33b", "gemma4_31b_it"])
def test_every_model_has_the_screening_specs(model):
    for stem in ("confidence_probe", "confidence_measure", "refusal_measure", "refusal_labels", "confidence_screen",
                 "refusal_screen", "budget_screen"):  # fmt: skip
        assert (ROOT / "jobs" / "explore" / f"{stem}_{model}.yaml").exists(), stem
