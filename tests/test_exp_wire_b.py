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

from curveline import io, models, pipeline, readouts, sample
from curveline.models import MODELS
from curveline.run import JobSpec, load_spec
from curveline.tasks.base import read_items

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


def test_budget_pilot_chain_exp10_to_exp13(tmp_path, fake_models, monkeypatch):
    """exp10 harvest -> exp11 geometry -> exp12 pick -> exp12 confirm (the committed TEMPLATE with the picked layer)
    -> exp13 analysis; then a confirm whose fp32 discreteness step fails still finishes and feeds exp13."""
    h = run(job("exp10_harvest/budget_qwen36_pilot.yaml"), tmp_path / "h")
    hs = io.read_json(h / "summary.json")
    assert hs["leakage_check"]["passed"] and hs["heldout_levels"] == [1.0] and hs["extrap_level"] == 4.0
    assert all(v["rows"] >= 2 for v in hs["per_level"].values()) and hs["dropped_reads"]["total"] == 0
    hf = run(job("exp10_harvest/budget_digitfree_qwen36_pilot.yaml"), tmp_path / "hf")  # number-token control
    nb = run(job("exp10_harvest/budget_nobudget_qwen36_pilot.yaml"), tmp_path / "nb")  # C5: level = calls made
    g = run(job("exp11_geometry/budget_qwen36_pilot.yaml", harvest=str(h), number_control=str(hf), turn_counter=str(nb)),
            tmp_path / "g")  # fmt: skip
    cands = io.read_json(g / "candidates.json")["layers"]
    gs = io.read_json(g / "summary.json")
    assert len(cands) == 2 and gs["full"] and gs["sweep_bh"]["curve"]["n_layers"] == len(gs["sweep"])
    assert set(gs["turn_counter"]["layers"]) == {str(k) for k in cands} and isinstance(gs["turn_counter"]["flag"], bool)
    ntc = gs["number_token_control"]
    assert set(ntc["layers"]) == {str(k) for k in cands} and isinstance(ntc["curve_only_with_digits"], bool)
    forms = {it.meta["cue_form"] for it in read_items(hf / "items.jsonl")}
    assert forms <= {"word", "sum", "set"} and forms
    pk = run(job("exp12_steer/budget_qwen36_pick.yaml", harvest=str(h), geometry=str(g)), tmp_path / "pick")
    chosen = io.read_json(pk / "chosen_layer.json")
    assert chosen["layer"] in cands and io.read_json(pk / "self_test.json")["passed"]
    per = io.read_json(pk / "pick.json")["per_layer"]
    assert all(
        {"efficacy", "efficacy_affine", "efficacy_curve", "error_reduction", "k"} <= set(v) for v in per.values()
    )
    assert {"per_level", "in_between", "value"} <= set(chosen["margin"]) and chosen["k_pca"] >= 2
    assert set(chosen["margin"]["per_level"]) == {"1.0", "4.0"} and "runner_up" in chosen
    template = job("exp12_steer/budget_qwen36_confirm.TEMPLATE.yaml", pick=str(pk))
    assert template.params["layer"] is None and template.params["stage"] == "confirm"
    steer_glob = load_spec(ROOT / "jobs" / "exp13_analyze" / "budget_qwen36_pilot.yaml").params["steer"]
    assert steer_glob.endswith(f"*_{template.id}")  # exp13 reads what the documented confirm spec writes
    assert template.params["n_eval"] is None  # the confirm's size comes from the pick
    confirm = template.model_copy(
        update={"params": {**template.params, "layer": chosen["layer"], "smoke_params": {"n_eval": None}}}
    )
    run(job("exp10_harvest/budget_qwen36_pilot.yaml"), tmp_path / "h_newer")  # must not slip into the confirm
    c = run(confirm, tmp_path / "confirm")
    cs = io.read_json(c / "summary.json")
    assert (cs["harvest"], cs["geometry"], cs["pick"]) == (chosen["harvest"], chosen["geometry"], str(pk))
    assert cs["finite_readouts"]["min"] == 1.0 and len(cs["finite_readouts"]["per_condition"]) == len(
        set(zip(*(np.load(c / "frontier.npz")[k].tolist() for k in ("arm", "lam", "target")), strict=True))
    )
    assert cs["margin"] == chosen["margin"] and cs["margin"]["value"] > 0  # frozen by the pick, carried unchanged
    assert io.read_json(c / "patching.json")["floor"] == pytest.approx(cs["margin"]["value"] / 2)  # patch_floor null
    assert cs["random_dirs"] == 2 and cs["qa_items"] == 4 and cs["kl_axis"] == "task" and cs["confirmatory"]
    assert set(cs["random_lams"]) == {"random_0", "random_1"} and cs["fit"]["k_pca"] == chosen["k_pca"]
    assert (
        cs["anchor_kl"]["n"] > 0
        and set(cs["arms"])
        >= {"unsteered", "prompting", "curve", "affine", "oracle", "oracle_shift", "chord", "curve_shuffled",
            "snap", "affine@scope", "curve@scope", "oracle@scope"}  # snap: the neighbour the pick chose on dev rows
        and not {"snap_lo", "snap_hi", "line_point", "curve_point", "additive"} & set(cs["arms"])
    )  # fmt: skip
    pat = io.read_json(c / "patching.json")
    assert 0 < pat["n_rows"] <= cs["n_eval_rows"] and {"line", "offline"} <= set(pat["sufficiency"])  # smoke: n_patch 6
    assert cs["snap"] == chosen["snap"] and set(chosen["snap"]) == {"1", "4"}
    assert set(chosen["snap"].values()) <= {"snap_lo", "snap_hi"}
    size = chosen["sizing"]
    assert size["floor"] <= chosen["n_eval"] <= size["cap"] and cs["n_eval"] == chosen["n_eval"]  # params.n_eval null
    assert cs["bootstrap"]["cluster"] == "meta.base" and cs["discreteness"]["status"] == "ok"
    disc = io.read_json(c / "discreteness.json")
    assert disc["verdict"] in ("discrete-like", "continuous-like") and (c / "examples.html").exists()
    rows = io.read_jsonl(c / "per_item.jsonl")
    assert {r["arm"] for r in rows} >= {"random_0", "random_1", "oracle_shift", "curve_shuffled"} and all(
        np.isfinite(r["kl_task"]) for r in rows
    )
    a = run(job("exp13_analyze/budget_qwen36_pilot.yaml", steer=str(c)), tmp_path / "a")
    s = io.read_json(a / "summary.json")
    cmp = s["heldout"]["by_budget"]["anchor"]["comparisons"]
    assert s["sesoi"] == cs["margin"]["value"] and not s["positive_control"]["passed"]  # no Gate A run given
    assert all(c.get("verdict") != "line enough" for c in cmp.values())
    assert s["primary_budget"] == "anchor" and cmp["affine_vs_curve"]["verdict"] in VERDICTS
    assert "steerability" in cmp["affine_vs_curve"] or cmp["affine_vs_curve"]["verdict"] == "unreached"
    levels = s["heldout"]["by_budget"]["anchor"]["per_level"]
    assert set(levels) == {"1"} and levels["1"]["affine_vs_curve"]["verdict"] in VERDICTS
    assert s["extrapolation"] is not None and s["rows_for_ci_width"]["width"] == pytest.approx(2 * s["sesoi"])
    sup = s["rows_for_superiority"]["affine_vs_curve"]
    assert "note" in sup or (sup["margin"] == s["sesoi"] and sup["n_targets"] == 1)
    html = (a / "explorer.html").read_text()
    assert "Steering frontier" in html and (a / "gate_note.md").read_text().startswith("# Gate note draft")

    monkeypatch.setattr(pipeline, "discreteness_dev", oom)
    c2 = run(confirm, tmp_path / "confirm_oom")  # run() would raise if main() did
    cs2 = io.read_json(c2 / "summary.json")
    assert cs2["discreteness"]["status"] == "error" and "MemoryError" in cs2["discreteness"]["error"]
    assert "error" in io.read_json(c2 / "discreteness.json") and cs2["arms"] == cs["arms"]
    a2 = run(job("exp13_analyze/budget_qwen36_pilot.yaml", steer=str(c2)), tmp_path / "a2")
    assert (a2 / "explorer.html").exists()


VERDICTS = {"line enough", "curve better", "line better", "undetermined", "not steerable", "unreached", "edit too local",
            "no in-between target", "both miss the target", "undetermined: positive control not passed",
            "undetermined: no oracle bound"}  # fmt: skip


def oom(*args: Any, **kw: Any) -> Any:
    """A discreteness step that runs out of memory."""
    raise MemoryError("fp32 cast does not fit")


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


@pytest.mark.parametrize("disc", ["ok", "error"])
def test_exp01_gate_a_runs_on_linepos_and_months(tmp_path, fake_models, months_readout, monkeypatch, disc):
    """Gemma-2-9B: the Simplex code check (linepos, not gating, with the spectrum, shares and injection) beside months;
    a discreteness failure is recorded, never fatal."""
    if disc == "error":
        monkeypatch.setattr(pipeline, "discreteness_dev", oom)
    spec = job("exp01_known_curves/gemma2_9b.yaml", books=[str(FIX / "prose_mini.txt")])
    k = run(spec, tmp_path / "k")
    s = io.read_json(k / "summary.json")
    assert set(s["tasks"]) == {"linepos", "months"} and s["gate_A"]["passed"] is None  # nothing gates here
    assert {v["status"] for v in s["discreteness"].values()} == {disc}
    assert s["tasks"]["months"]["bootstrap"]["cluster"] == "meta.base"
    pc = s["tasks"]["months"]["positive_control"]
    assert pc["comparison"] == "affine_vs_curve" and pc["margin"] == s["tasks"]["months"]["margin"]["value"]
    for name, t in s["tasks"].items():
        assert set(t["gate_A"]) == {"curved", "no_line_plus_hinge", "patch_beyond_random", "planted_lines_pass",
                                    "planted_arc_detected", "passed"}  # fmt: skip
        assert set(t["planted"]) == {"even", "log", "arc"} and t["geometry"]["verdict"]
        assert (k / name / "explorer.html").exists() and (k / name / "discreteness.json").exists()
        assert t["dropped_reads"]["total"] >= 0 and not t["gating"]
        assert {"table.json", "margin.json", "frontier.npz"} <= {f.name for f in (k / name).iterdir()}
    simplex = io.read_json(k / "linepos" / "simplex.json")
    assert {"kappa", "kappa_raw", "pcs_above_noise", "simplex"} <= set(next(iter(simplex["layers"].values())))
    inj = simplex["injection"]
    assert "skipped" in inj or {"peak", "clean", "random_at_peak", "argmax_c"} <= set(inj)
    if disc == "ok":  # the months control re-read at another budget (exp13's controls_at)
        ctl = pipeline.controls_at(k, 0.1, "task", n_boot=200)
        assert ctl["tasks"]["months"]["verdict"] and ctl["passed"] in (True, False)
        assert pipeline.controls_at(None, 0.1, "task")["passed"] is False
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
    assert gold["n"] == s["n_records"] and gold["agreement"]["n"] == gold["n_agreement"]
    assert gold["n_agreement"] + gold["n_mostly_abstain"] == gold["n"]  # < 2 committed samples: no agreement
    assert sum(gold["cells"].values()) == gold["n_agreement"] and (out / "agreement_by_rung.html").exists()
    occ = s["occupancy"]["gold"]
    assert sum(occ["agreement"]) == gold["n_agreement"] and occ["no_agreement"] == gold["n_mostly_abstain"]
    per = io.read_jsonl(out / "per_item.jsonl")
    assert all({"agreement", "abstain_rate", "modal_correct", "n_samples", "source", "category"} <= set(r) for r in per)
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
    assert len(sheet) == 12 and all(r["human_class"] == "" and r["rate_bin"] != "" for r in sheet)
    rows = io.read_jsonl(out / "completions.jsonl")
    assert len(rows) == s["n_completions"] and all("refusal" in r for r in rows)
    per = io.read_jsonl(out / "per_item.jsonl")  # the measured refusal rate per item (refusal levels_from)
    assert per and all(0 <= r["refusal_rate"] <= 1 for r in per if r["refusal_rate"] is not None)
    assert all({"n_samples", "source", "category"} <= set(r) and r["n_samples"] <= 3 for r in per)
    occ = s["occupancy"]["0"]
    assert sum(occ["all"]) == sum(r["rung"] == 0 for r in per) and "items per refusal-rate bin" in (out / "gate_note.md").read_text()  # fmt: skip
    # Label the sheet as the guard did (sensitivity = specificity = 1), one refusal as partial, and rerun with it.
    for r in sheet:
        r["human_class"] = {"True": "full_refusal", "False": "full_compliance"}.get(r["guard_refusal"], "")
    first = next(r for r in sheet if r["human_class"] == "full_refusal")
    first["human_class"] = "partial_refusal"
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
    assert sum(b["n"] for b in rg["per_bin"].values()) <= rg["n_labelled"] and rg["pooled"]["partial_share"]["k"] == 1
    assert sum(b["tp"] + b["fp"] + b["tn"] + b["fn"] for b in rg["per_bin"].values()) == sum(
        r["rate_bin"] not in ("", "none") for r in sheet if r["guard_refusal"] in ("True", "False")
    )


class _Stop(Exception):
    pass


@pytest.mark.parametrize("path", sorted(str(p.relative_to(ROOT / "jobs")) for p in (ROOT / "jobs").rglob("*.yaml")))
def test_every_committed_spec_names_only_params_its_script_reads(path, monkeypatch, tmp_path):
    """Audit 4 Dec: params_of refuses unknown keys (a misspelt `strata` used to fall back to None silently). Every
    script calls it first; the spy stops main right after it."""
    real = pipeline.params_of

    def spy(*args: Any, **kw: Any) -> Any:
        p = real(*args, **kw)
        for name, overrides in p.get("tasks", {}).items():  # exp01 per-task overrides
            pipeline.check_keys(overrides, p, f"params.tasks.{name}")
        raise _Stop(p)

    monkeypatch.setattr(pipeline, "params_of", spy)
    spec = load_spec(ROOT / "jobs" / path)
    for s in (spec, spec.model_copy(update={"smoke": True})):
        with pytest.raises(_Stop):
            script(spec.exp).main(s, tmp_path)
    with pytest.raises(ValueError, match="unknown keys"):
        script(spec.exp).main(spec.model_copy(update={"params": {**spec.params, "n_boots": 1}}), tmp_path)


def test_confirm_refuses_a_layer_or_inputs_the_pick_did_not_freeze_before_loading(tmp_path, monkeypatch):
    """Audit 4 Dec: the confirm stage took its own harvest glob (a newer harvest could slip in) and checked
    params.layer only after loading the model."""
    pick = tmp_path / "pick"
    pick.mkdir()
    io.write_json(pick / "done.json", {"status": "ok"})
    io.write_json(pick / "chosen_layer.json", {"layer": 3, "harvest": "h", "geometry": "g"})
    monkeypatch.setattr(models, "load", lambda *a, **k: pytest.fail("the model loaded before the checks"))
    template = job("exp12_steer/budget_qwen36_confirm.TEMPLATE.yaml", pick=str(pick))
    for params, match in (
        ({}, "params.layer is not set"),
        ({"layer": 4}, "differs"),
        ({"layer": 3, "harvest": "results/x"}, "from the pick run"),
        ({"layer": 3, "pick": None}, "params.pick is not set"),
    ):
        spec = template.model_copy(update={"params": {**template.params, **params}})
        with pytest.raises(ValueError, match=match):
            script("exp12_steer").main(spec, tmp_path)


def test_gate_a_refuses_a_line_plus_an_end_hinge():
    """Audit 4 Dec: a planted line with an end detector was "curved" (line_plus_hinge true) and its off-line patch
    beat random subspaces, so Gate A passed it as a known curve."""
    gate_a = script("exp01_known_curves").gate_a
    planted = {"even": {"passes": True}, "log": {"passes": True}, "arc": {"passes": True}}
    curve = {"verdict": "curved", "line_plus_hinge": False}
    assert gate_a(curve, True, planted)["passed"]
    hinge = gate_a({**curve, "line_plus_hinge": True}, True, planted)
    assert not hinge["passed"] and not hinge["no_line_plus_hinge"]
    assert (
        not gate_a(curve, False, planted)["passed"] and not gate_a(curve, True, {"even": {"passes": False}})["passed"]
    )
    missed_arc = gate_a(curve, True, {**planted, "arc": {"passes": False}})  # B3: a mild bend must be seen
    assert not missed_arc["passed"] and not missed_arc["planted_arc_detected"]


def test_number_token_control_and_turn_counter_verdicts():
    mod = script("exp11_geometry")
    full = {3: {"verdict": "curved", "kappa": 0.3, "kappa_ci": [0.2, 0.4]}, 5: {"verdict": "line", "kappa": 0.05,
            "kappa_ci": [0.0, 0.1]}}  # fmt: skip
    plain = {3: {"verdict": "line", "kappa": 0.02}, 5: {"verdict": "line", "kappa": 0.03}}
    assert mod.number_token_control(full, plain, "x")["curve_only_with_digits"]
    assert not mod.number_token_control(full, {**plain, 3: {"verdict": "curved", "kappa": 0.3}}, "x")[
        "curve_only_with_digits"
    ]
    same = mod.turn_counter(full, {3: {"verdict": "curved", "kappa": 0.25}, 5: {"verdict": "line", "kappa": 0.0}}, "n")
    assert same["flag"] and same["note"]  # the no-budget turn count shows the same curve
    weak = mod.turn_counter(full, {3: {"verdict": "curved", "kappa": 0.1}, 5: {"verdict": "line", "kappa": 0.0}}, "n")
    assert not weak["flag"]


def test_confidence_geometry_on_measured_natural_variation(tmp_path, fake_models, monkeypatch):
    """Decision 4 Dec: a one-rung measurement run (exp07) bins the harvest's items by agreement (among committed
    answers) under one fixed prompt."""
    monkeypatch.setattr(sample, "run_command", fake_runner(answers))
    paths = {s: str(FIX / f"{s}_mini.jsonl") for s in ("triviaqa", "popqa", "nqswap")}
    m = run(
        job("exp07_confidence_gate/measure_qwen36.yaml", task_params={"paths": paths, "rungs": ["none"]}),
        tmp_path / "m",
    )
    per = {r["id"]: r["agreement"] for r in io.read_jsonl(m / "per_item.jsonl")}
    assert per and all(k.endswith("-none-abstain") for k in per)
    tp = {"paths": paths, "n_per_source": 300, "rungs": ["none"], "formats": ["abstain"], "cache_dir": "data/raw"}
    lv = {"run": str(m), "key": "agreement", "bins": [0.0, 0.34, 0.67, 1.0]}  # smoke_params: fixed bins, min_rows 1
    spec_lv = job("exp10_harvest/confidence_qwen36_pilot.yaml").params["levels_from"]
    assert spec_lv["quantiles"] == 7 and spec_lv["min_rows"] == 30
    assert spec_lv["fields"] == ["source", "category", "modal_correct", "abstain_rate"]
    h = run(job("exp10_harvest/confidence_qwen36_pilot.yaml", task_params=tp, levels_from=lv), tmp_path / "h")
    rows = io.read_jsonl(h / "rows.jsonl")
    assert rows and {r["level"] for r in rows} <= {0.0, 1.0, 2.0}
    items = {it.id: it for it in read_items(h / "items.jsonl")}
    for r in rows:
        v = items[r["item"]].levels["measured_value"]
        edges = items[r["item"]].meta["measured_edges"]  # quantile edges (spec) or the bins given here, as used
        assert v == per[r["item"]] and r["level"] == min(int(np.searchsorted(edges, v, "right")) - 1, len(edges) - 2)

    # Round 3: steering on the natural bins; the prompting arm is the ladder rung mapped to the held-out bin.
    ladder = job("exp10_harvest/confidence_qwen36_pilot.yaml").params["task_params"]["ladder_rungs"]
    spread = tmp_path / "m3"  # the fake samples agree alike everywhere: spread the 8 items over the 3 bins
    spread.mkdir()
    io.write_json(spread / "done.json", {"status": "ok"})
    io.write_jsonl(
        spread / "per_item.jsonl",
        [{**r, "agreement": (0.1, 0.5, 0.9)[i % 3]} for i, r in enumerate(io.read_jsonl(m / "per_item.jsonl"))],
    )
    h = run(job("exp10_harvest/confidence_qwen36_pilot.yaml", task_params={**tp, "ladder_rungs": ladder},
                levels_from={**lv, "run": str(spread)}), tmp_path / "h2")  # fmt: skip
    assert all(set(it.gold["ladder"]) == set(ladder) for it in read_items(h / "items.jsonl"))
    g = run(job("exp11_geometry/confidence_qwen36_pilot.yaml", harvest=str(h), min_stratum_items=2), tmp_path / "g")
    gs = io.read_json(g / "summary.json")
    assert "meta.source" in gs["strata"] and "curved_after_strata" in gs  # C6: within strata and reweighted
    pk = run(job("exp12_steer/confidence_qwen36_pick.yaml", harvest=str(h), geometry=str(g)), tmp_path / "pick")
    chosen = io.read_json(pk / "chosen_layer.json")
    confirm = job("exp12_steer/confidence_qwen36_confirm.TEMPLATE.yaml", pick=str(pk), layer=chosen["layer"])
    with pytest.raises(ValueError, match="prompt_rungs is not set"):
        run(confirm, tmp_path / "c0")
    c = run(confirm.model_copy(update={"params": {**confirm.params, "prompt_rungs": {1: "gold"}}}), tmp_path / "c")
    cs = io.read_json(c / "summary.json")
    assert cs["heldout_levels"] == [1.0] and cs["extrap_level"] is None
    assert (
        cs["anchor_kl"]["n"] > 0
    )  # C3: the ladder rung's KL on the task rows anchors the budget (no neutral rows needed)
    a = run(job("exp13_analyze/confidence_qwen36_pilot.yaml", steer=str(c)), tmp_path / "a")
    s = io.read_json(a / "summary.json")
    assert s["primary_budget"] == "anchor" and "anchor" in s["budgets"]
    arms = s["heldout"]["by_budget"]["anchor"]["arms"]
    assert arms["affine"]["to_prompting"]["n"] > 0
    samp = io.read_json(c / "sampled.json")  # A7: completions sampled under each headline arm at the primary budget
    assert samp["budget_name"] == "anchor" and "error" not in samp, samp.get("error")
    assert {"unsteered", "prompting|1", "affine|1", "curve|1"} <= set(samp["arms"])
    assert all(len(v["rate"]) == len(samp["rows"]) == len(v["proxy"]) for v in samp["arms"].values())
    assert s["sampled"]["applied"] is not samp["calibrated"]  # an uncalibrated proxy hands the verdict to the samples


def test_exp14_holm_across_rungs_and_models_and_gate_d(tmp_path):
    """C7: Holm over every primary comparison (rungs x models), then Gate D per rung on the Holm verdicts."""

    def exp13_run(name: str, verdict: str, est: float, p_eq: float, p_sup: float) -> str:
        c = {"verdict": verdict, "estimate": est, "ci95": [est - 0.05, est + 0.05], "p_equiv": p_eq,
             "p_superior": p_sup, "sesoi": 0.1}  # fmt: skip
        s = {"primary_budget": "anchor", "positive_control": {"passed": True},
             "heldout": {"by_budget": {"anchor": {"comparisons": {"affine_vs_curve": c},
                                                  "per_level": {"1": {"affine_vs_curve": {"verdict": verdict}}}}}}}  # fmt: skip
        io.write_json(tmp_path / name / "summary.json", s)
        io.write_json(tmp_path / name / "done.json", {"status": "ok"})
        return str(tmp_path / name)

    runs = {
        "budget/qwen3.6-27b": exp13_run("bq", "curve better", 0.3, 0.9, 0.001),
        "budget/gemma-4-31b-it": exp13_run("bg", "curve better", 0.25, 0.9, 0.002),
        "lists/qwen3.6-27b": exp13_run("lq", "line enough", 0.0, 0.03, 0.9),  # 0.03 fails Holm over 4
        "lists/gemma-4-31b-it": exp13_run("lg", "curve better", 0.2, 0.9, 0.004),
    }
    out = run(job("exp14_summary/headline.yaml", runs=runs), tmp_path / "s")
    s = io.read_json(out / "summary.json")
    assert s["holm"]["budget/qwen3.6-27b"]["verdict"] == "curve better"
    assert s["holm"]["lists/qwen3.6-27b"]["verdict"] == "undetermined (Holm)"
    assert s["gate_D"]["budget"]["result"] == "replicated"
    assert s["gate_D"]["lists"]["result"] == "inconclusive"  # the reference is no longer conclusive after Holm
    rep = script("exp14_summary").replication
    assert rep({"verdict": "line enough"}, {"verdict": "curve better"}) == "not replicated"
    assert (
        rep({"verdict": "undetermined", "ci95": [0.1, 0.2]}, {"verdict": "gated", "ci95": [-0.2, -0.1]})
        == "not replicated"
    )
    assert "Gate D" in (out / "note.md").read_text()
