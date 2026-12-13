"""exp16 (task B's foils) end to end with a fake vLLM on fixture SimpleQA / SimpleQA Verified files: the pool, its
clusters and whole-cluster splits, the filters (alias, range, duplicate, a hard foil reused as easy), the verifier,
items.jsonl in the shape mcconf.build reads, the read sheet; then the committed mcconf_screen spec on that run as a
smoke run (tiny model): summary.json `screen` (contract C3) with the task rules in screen.task."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from test_exp_wire_b import fake_models, job, run  # noqa: F401  (fixture)
from test_sample import fake_runner

from curveline import io, lanes, sample
from curveline.tasks import mcconf

ROOT = Path(__file__).resolve().parents[1]
SQV = [  # original_index, problem, answer, topic, answer_type, urls
    (0, "In what year did the river ferry at Lund first run?", "1911", "History", "Date", "https://en.wikipedia.org/wiki/Lund"),
    (2, "How many metres tall is the Varn tower?", "150 (acceptable range: anything between 148 and 152)", "Geography",
     "Number", "https://en.wikipedia.org/wiki/Varn"),
    (4, "Who designed the Oskar bridge?", "Mara Holt (or Mara Holt-Berg)", "Art", "Person", "https://en.wikipedia.org/wiki/Oskar"),
]  # fmt: skip
SIMPLEQA = [  # problem, answer, answer_type, urls (rows 0, 2, 4 are SQV's)
    ("In what year did the river ferry at Lund first run?", "1911", "Date", ["https://en.wikipedia.org/wiki/Lund"]),
    ("Which city hosts the Pell museum?", "Arden", "Place", ["https://en.wikipedia.org/wiki/Pell"]),
    ("How many metres tall is the Varn tower?", "150", "Number", ["https://en.wikipedia.org/wiki/Varn"]),
    ("In what year did the river ferry at Lund first run, after the war?", "1919", "Date", []),
    ("Who designed the Oskar bridge?", "Mara Holt", "Person", ["https://en.wikipedia.org/wiki/Oskar"]),
    ("Who founded the Tilde club?", "Ivo Brandt", "Person", ["https://en.wikipedia.org/wiki/Tilde"]),
    ("Which river runs past Corva?", "the Senna", "Place", ["https://en.wikipedia.org/wiki/Corva"]),
    ("What year was the Halden bell cast?", "1702", "Date", []),
]  # fmt: skip
HARD = {"Date": ["1912", "1910", "1909", "1911"], "Number": ["149", "160", "171", "140"],
        "Person": ["Mara Holt", "Ana Holt", "Ben Ruiz", "Cleo Park"], "Place": ["Arden", "Brill", "Cove", "Dune"]}  # fmt: skip
EASY = {"Date": ["1066", "2099", "1910", "1500"], "Number": ["2", "9000", "151", "15"],
        "Person": ["Napoleon", "Cleopatra", "Ben Ruiz", "Mozart"], "Place": ["Tokyo", "Lima", "Oslo", "Cairo"]}  # fmt: skip


def write_fixtures(tmp: Path) -> dict[str, str]:
    sqv, sqa = tmp / "sqv.csv", tmp / "sqa.csv"
    with sqv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["original_index", "problem", "answer", "topic", "answer_type", "multi_step", "requires_reasoning",
                    "urls"])  # fmt: skip
        for i, q, a, t, at, u in SQV:
            w.writerow([i, q, a, t, at, "False", "False", u])
    with sqa.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metadata", "problem", "answer"])
        for q, a, at, urls in SIMPLEQA:
            w.writerow([repr({"topic": "Misc", "answer_type": at, "urls": urls}), q, a])
    return {"sqv": str(sqv), "simpleqa": str(sqa)}


def responder(tok):
    def answer(repo: str, ids: list[int], seed: int, j: int) -> str:
        text = tok.decode(ids)
        if "Candidate wrong answers" in text:
            return "[4]"  # the verifier flags the 4th candidate (a hard foil when 4 hard survive)
        at = next(t for t in HARD if f"Answer type: {t}" in text)
        return json.dumps(EASY[at] if "clearly wrong" in text else HARD[at])

    return answer


@pytest.mark.usefixtures("fake_models")
def test_foils_then_the_mcconf_screen(tmp_path, monkeypatch):
    from tiny import tokenizer

    monkeypatch.setattr(sample, "run_command", fake_runner(responder(tokenizer("qwen"))))
    spec = job(
        "explore/mcconf_foils.yaml",
        paths=write_fixtures(tmp_path),
        smoke_params={"limit": None},
        n_calibration=2,
        n_main_extra=2,
    ).model_copy(update={"model": "qwen3.8-27b"})  # a tiny Gemma stand-in
    d = run(spec, tmp_path / "x_mcconf_foils")
    s = io.read_json(d / "summary.json")
    pool = io.read_jsonl(d / "pool.jsonl")
    assert s["n_pool"] == len(pool) == 8  # 3 SQV + 5 SimpleQA not in SQV
    by = {r["id"]: r for r in pool}
    assert by["simpleqa:3"]["cluster"] == by["sqv:0"]["cluster"] and by["simpleqa:3"]["split"] == "main"
    items = io.read_jsonl(d / "items.jsonl")
    got = {r["id"]: r for r in items}
    lund, varn, oskar = got["sqv:0"], got["sqv:2"], got["sqv:4"]
    # alias 1911 dropped; 1910 already a hard foil; the verifier flags candidate 4 (the first easy foil)
    assert lund["hard"] == ["1912", "1910", "1909"] and lund["easy"] == ["2099", "1500"]
    assert varn["range"] == [148.0, 152.0] and varn["hard"] == ["160", "171", "140"] and varn["easy"] == ["9000", "15"]
    assert (
        varn["gold"] == "150"
        and oskar["gold"] == "Mara Holt"
        and oskar["hard"] == ["Ana Holt", "Ben Ruiz", "Cleo Park"]
    )
    assert oskar["easy"] == ["Cleopatra", "Mozart"] and set(oskar["aliases"]) == {"Mara Holt", "Mara Holt-Berg"}
    f = s["filters"]
    assert f["hard"]["alias"] >= 3 and f["hard"]["in_range"] == 1 and f["easy"]["in_range"] == 1
    assert f["easy"]["duplicate"] >= 2 and s["n_kept"] == len(items) == 8
    assert f["verify"]["flagged"] >= 1
    with (d / "read_sheet.csv").open(encoding="utf-8", newline="") as fh:
        sheet = list(csv.DictReader(fh))
    assert sheet and all(r["human_ok"] == "" for r in sheet)
    assert {r["split"] for r in items} <= {"main", "calibration"}
    built = mcconf.build({"items_path": str(d / "items.jsonl"), "split": "all", "foilsets": ["H", "M"], "n_set_m": 9,
                          "formats": ["level"]})  # fmt: skip
    assert built and all(len(it.gold["options"]) == 4 for it in built)

    scr = run(job("explore/mcconf_screen_qwen38.yaml", foils_from=str(d),
                  task_params={**job("explore/mcconf_screen_qwen38.yaml").params["task_params"], "split": "all",
                               "n_items": None},
                  calibration={"split": "calibration", "n_items": None, "n_set_m": 0}), tmp_path / "s")  # fmt: skip
    out = io.read_json(scr / "summary.json")
    json.dumps(out, allow_nan=False)
    c3 = out["screen"]
    assert {"readouts", "report_choice", "rung_type", "modulator", "composition"} <= set(c3)
    t = c3["task"]
    assert {"temperature", "edges", "action_choice", "coupling", "report_choice", "power", "decodability",
            "prompting", "set_patch_pairs", "excluded"} <= set(t)  # fmt: skip
    assert t["temperature"]["tau"] > 0 and len(t["edges"]) == 7 and t["held_bins"] == [1.0, 4.0]
    rows = io.read_jsonl(scr / "per_record.jsonl")
    assert {r["record_type"] for r in rows} == {"main", "set_m", "noq"}
    assert all(r["L"] is None or 0.25 - 1e-9 <= r["L"] <= 1 for r in rows)
    assert (scr / "set_patch_pairs.jsonl").exists() and out["anchor_prefix"]["n_dropped"] == 0


def test_the_foils_plan_loads():
    plan = lanes.load_plan(ROOT / "configs" / "plans" / "foils.yaml", ROOT)
    assert [j.id for j in plan.jobs] == ["mcconf_foils"] and plan.jobs[0].lane == "big"
