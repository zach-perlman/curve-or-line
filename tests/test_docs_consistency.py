"""The docs stay true to the code and to each other: every budget spec agrees on the levels SPEC.md and PIPELINE.md
state (rotation A, and rotation B's re-derived from the same harvest), every relative markdown link resolves, every quoted doc section ("SPEC.md, "Verdicts"") names a real heading,
nothing points into the deleted docs/history/, and the RUNBOOK cost table's subtotals and totals are the sums of its
rows."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from curveline.run import JobSpec, load_spec
from curveline.tasks import base

ROOT = Path(__file__).resolve().parents[1]
# docs/SPEC.md "Levels" and docs/PIPELINE.md "Words used below": the budget levels (calls left r)
TRAIN, HELD, EXTRAP, DESCRIPTIVE = [1.0, 3.0, 4.0, 6.0, 7.0], [2.0, 5.0], 8.0, [0.0]
LEVELS_TEXT = "train 1, 3, 4, 6, 7; held out 2, 5; extrapolation 8"
# rotation B (params.split.heldout [3, 6] in exp11-13; the same harvest): docs/SPEC.md "Levels", PIPELINE.md "Level"
TRAIN_B, HELD_B = [1.0, 2.0, 4.0, 5.0, 7.0], [3.0, 6.0]
LEVELS_TEXT_B = "rotation B: train 1, 2, 4, 5, 7; held out 3, 6"
# budget harvests whose level is not calls left r (their own quantity, their own split); the no-budget guards read the
# main harvest's k-cut bases at the pseudo-level r = N - k, so they are not here
OTHER_QUANTITY = {"harvest_budget_digit_qwen36_pilot": "N"}
# "held out 2, 5", "held-out levels r = 2 and r = 5", "held-out level (2, 5", "held-out r = 2 and 5"
HELD_PAIR = re.compile(r"held[- ]out (?:levels? )?(?:r = )?\(?(\d+)(?:, | and )(?:r = )?(\d+)")


def _specs() -> dict[str, tuple[Path, JobSpec]]:
    """Every job spec by id (a confirm not written yet: its TEMPLATE)."""
    out: dict[str, tuple[Path, JobSpec]] = {}
    for path in sorted((ROOT / "jobs").rglob("*.yaml")):
        spec = load_spec(path)
        if spec.id not in out or ".TEMPLATE" in out[spec.id][0].name:
            out[spec.id] = (path, spec)
    return out


SPECS = _specs()


def _upstream(spec: JobSpec, key: str) -> JobSpec:
    """The spec of the run a params glob names (results/<exp>/*_<id> or runs/explore/<exp>/*_<id>)."""
    run_id = str(spec.params[key]).rsplit("/", 1)[-1].split("*_", 1)[-1]
    assert run_id in SPECS, f"{spec.id}: params.{key} names no job spec ({spec.params[key]})"
    return SPECS[run_id][1]


def _split(harvest: JobSpec) -> dict:
    """The levels a harvest spec's params.split gives over params.level_range, by the code's own rule
    (prompts.splits: descriptive levels first, then base.split_levels_extrap / split_levels)."""
    p, s = harvest.params, harvest.params["split"]
    lo, hi = p["level_range"]
    levels = [float(x) for x in range(int(lo), int(hi) + 1)]
    desc = sorted({float(x) for x in s.get("descriptive") or []} & set(levels))
    dial = [x for x in levels if x not in desc]
    if s.get("extrap"):
        train, held, ext = base.split_levels_extrap(dial, s["every"], s["offset"], side=s["extrap"])
    else:
        (train, held), ext = base.split_levels(dial, s["every"], s["offset"]), None
    return {"train": sorted(train), "held": sorted(held), "extrap": ext, "descriptive": desc}


CANON = {"train": TRAIN, "held": HELD, "extrap": EXTRAP, "descriptive": DESCRIPTIVE}
HARVESTS = [s for _, s in SPECS.values() if s.exp == "exp10_harvest" and s.params.get("task") == "budget"]
STAGES = ("exp11_geometry", "exp12_steer", "exp13_analyze")
CHAIN = [s for _, s in SPECS.values() if s.exp in STAGES and "budget" in s.id]


def _harvest_of(spec: JobSpec) -> JobSpec:
    """Walk params up the chain (exp13 steer -> exp12 confirm pick -> pick / geometry harvest) to the harvest spec."""
    for key in ("harvest", "pick", "steer"):
        if spec.params.get(key):
            up = _upstream(spec, key)
            return up if up.exp == "exp10_harvest" else _harvest_of(up)
    raise AssertionError(f"{spec.id}: no harvest, pick or steer in params")


def test_the_budget_specs_find_their_chains():
    assert len(HARVESTS) >= 8 and len(CHAIN) >= 16  # main, digit-free, no-budget, digit harvests; exp11-13 per model
    for model in ("qwen36", "gemma4_31b_it"):  # both rotations' geometry, pick, confirm and analysis per model
        for rot in ("", "rotb_"):
            assert {f"geometry_budget_{rot}{model}_pilot", f"steer_budget_{rot}{model}_pick",
                    f"steer_budget_{rot}{model}_confirm", f"analyze_budget_{rot}{model}_confirm"} <= set(SPECS)  # fmt: skip
    assert {s.id for s in HARVESTS if s.params["level_key"] != "r"} == set(OTHER_QUANTITY)
    assert all(s.params["level_key"] == q for s in HARVESTS if (q := OTHER_QUANTITY.get(s.id)))


@pytest.mark.parametrize("harvest", [s for s in HARVESTS if s.id not in OTHER_QUANTITY], ids=lambda s: s.id)
def test_every_budget_harvest_on_calls_left_splits_the_spec_levels(harvest):
    assert harvest.params["level_key"] == "r"
    assert _split(harvest) == CANON, harvest.id
    if "twin_levels" in harvest.params:  # twinned: every base rendered at every level of the range
        lo, hi = harvest.params["level_range"]
        assert harvest.params["twin_levels"] == list(range(lo, hi + 1)), harvest.id


def _rotation(spec: JobSpec) -> list[float] | None:
    """A spec's held-out rotation (params.split.heldout; None: the harvest's own split, rotation A)."""
    h = (spec.params.get("split") or {}).get("heldout")
    return None if h is None else [float(x) for x in h]


@pytest.mark.parametrize("spec", CHAIN, ids=lambda s: s.id)
def test_every_budget_geometry_pick_confirm_and_analysis_reads_a_harvest_with_the_spec_levels(spec):
    harvest = _harvest_of(spec)
    assert harvest.params["level_key"] == "r" and _split(harvest) == CANON, (spec.id, harvest.id)
    rot = _rotation(spec)  # rotation B re-derives its levels from that harvest's split (base.rotate_levels)
    assert base.rotate_levels(TRAIN, HELD, rot) == ((TRAIN_B, HELD_B) if rot else (TRAIN, HELD)), spec.id
    assert ("_rotb_" in spec.id) == (rot is not None), spec.id  # the rotation is in the id
    for key in ("pick", "steer", "geometry"):  # one rotation along the chain (the harvest is shared)
        if spec.params.get(key):
            assert _rotation(_upstream(spec, key)) == rot, (spec.id, key)
    for key in ("number_control", "turn_counter", "geometry"):  # the guards and the geometry exist as specs
        if spec.params.get(key):
            _upstream(spec, key)
    gate = spec.params.get("readout_from")
    assert gate is None or gate == harvest.params.get("readout_from"), spec.id  # one Gate B run along the chain


@pytest.mark.parametrize("model", ["qwen36", "gemma4_31b_it"])
def test_gate_b_reads_the_harvest_grid_and_its_held_out_levels(model):
    gate = SPECS[f"budget_gate_{model}"][1].params
    harvest = SPECS[f"harvest_budget_{model}_pilot"][1].params
    assert [float(x) for x in gate["heldout_r"]] == HELD
    assert gate["r_range"] == [min(TRAIN + HELD), EXTRAP]  # gradedness on every dial level, r = 0 descriptive
    assert gate["N"] == harvest["task_params"]["N_main"]


@pytest.mark.parametrize("path", [p for p, s in SPECS.values() if "budget" in s.id and s.exp != "exp00_sanity"],
                         ids=lambda p: p.stem)  # fmt: skip
def test_budget_spec_prose_names_the_current_held_out_levels(path):
    """Rotation A's specs name only 2, 5; rotation B's name 3, 6, and 2, 5 only as rotation A's (Gate B's gaps)."""
    pairs = [[float(a), float(b)] for a, b in HELD_PAIR.findall(path.read_text())]
    if "_rotb_" in path.name:
        assert HELD_B in pairs and all(x in (HELD, HELD_B) for x in pairs), (path.name, pairs)
    else:
        assert all(x == HELD for x in pairs), (path.name, pairs)


def test_spec_and_pipeline_state_the_same_budget_levels():
    for doc in ("SPEC.md", "PIPELINE.md"):
        text = " ".join((ROOT / "docs" / doc).read_text().split())
        assert LEVELS_TEXT in text and LEVELS_TEXT_B in text, doc


def test_the_pipeline_figure_draws_both_budget_rotations():
    """docs/figures/pipeline.html panel B: one row of levels per rotation, the held-out circles where the specs hold out."""
    html = (ROOT / "docs" / "figures" / "pipeline.html").read_text()
    panel = html[
        html.index('aria-label="Budget levels') : html.index("</svg>", html.index('aria-label="Budget levels'))
    ]
    rows = re.findall(r'<text class="sv" x="88" y="(\d+)" text-anchor="end">rotation ([AB])</text>', panel)
    assert [r for _, r in rows] == ["A", "B"]
    for (y, name), held in zip(rows, (HELD, HELD_B), strict=True):
        cy = int(y) - 4  # the row's circles: open (white fill, solid stroke) at its held-out levels
        hollow = re.findall(
            rf'<circle cx="(\d+)" cy="{cy}" r="8" fill="#fff" stroke="#2f69a3" stroke-width="2.4"/>', panel
        )
        assert [(int(x) - 110) / 52 for x in hollow] == held, name
    text = " ".join(html.split())
    assert "A holds out 2 and 5 (train 1, 3, 4, 6, 7), B holds out 3 and 6 (train 1, 2, 4, 5, 7)" in text


def _markdown() -> list[Path]:
    return sorted([*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md")])


@pytest.mark.parametrize("doc", _markdown(), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_every_relative_markdown_link_resolves(doc):
    text = re.sub(r"```.*?```", "", doc.read_text(), flags=re.S)  # code blocks hold no links
    text = re.sub(r"`[^`\n]*`", "", text)
    for target in re.findall(r"\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", text):
        if target.startswith(("http://", "https://", "mailto:", "#", "/")):
            continue
        assert (doc.parent / target.split("#", 1)[0]).exists(), (doc.relative_to(ROOT).as_posix(), target)


def test_nothing_points_into_the_deleted_history_folder():
    # docs/history/ was deleted (history lives in git): no doc or test names it or the files it held
    names = ("INTERFACE_NOTES", "research_report", "style_digest", "docs/history", "history/EXPERIMENTS")
    for f in [*_markdown(), *(ROOT / "tests").glob("*.py")]:
        if f.name == Path(__file__).name:
            continue
        text = f.read_text(errors="replace")
        assert not [n for n in names if n in text], f.relative_to(ROOT).as_posix()


DOCS = {p.stem: p for p in _markdown()}
# a doc name, then a quoted section: RUNBOOK "Day-1 checks", SPEC.md, "Verdicts", [PIPELINE](docs/PIPELINE.md) "Phases"
SECTION_REF = re.compile(r"\b(" + "|".join(sorted(DOCS, key=len, reverse=True)) + r')(?:\.md\)?,?)? "([^"\n]{3,60})"')


def _headings(doc: Path) -> list[str]:
    text = re.sub(r"```.*?```", "", doc.read_text(), flags=re.S)
    return [ln.lstrip("#").strip().lower() for ln in text.splitlines() if ln.startswith("#")]


def _section_refs() -> list[tuple[str, str, str]]:
    """(file, doc, section) for every quoted section of a doc named in the docs, the code, the specs and the plans."""
    files = [*_markdown(), ROOT / "Makefile", *(ROOT / "src").rglob("*.py"), *(ROOT / "scripts").glob("*")]
    files += [*(ROOT / "jobs").rglob("*.yaml"), *(ROOT / "configs").rglob("*.yaml"), *(ROOT / "tests").glob("*.py")]
    out = []
    for f in files:
        if f.is_file() and f.name != Path(__file__).name:
            for doc, section in SECTION_REF.findall(f.read_text(errors="replace")):
                out.append((f.relative_to(ROOT).as_posix(), doc, section))
    return out


def test_every_quoted_doc_section_is_a_heading_of_that_doc():
    refs = _section_refs()
    assert len(refs) >= 20  # README's table alone quotes dozens
    bad = [(f, d, s) for f, d, s in refs if not any(s.lower() in h for h in _headings(DOCS[d]))]
    assert not bad, bad


def _cost_rows() -> list[tuple[str, str, list[tuple[float, float]]]]:
    """The RUNBOOK "Time and cost" table: (row, phase, [(low, high) per numeric column])."""
    section = (ROOT / "docs" / "RUNBOOK.md").read_text().split("## Time and cost", 1)[1]
    lines = [ln for ln in section.splitlines() if ln.startswith("| ") and not ln.startswith("| ---")][1:]
    lines = lines[: next(i for i, ln in enumerate(lines) if "All in" in ln) + 1]

    def span(cell: str) -> tuple[float, float]:
        c = cell.strip().strip("*").strip()
        if c in ("-", ""):
            return (0.0, 0.0)
        m = re.fullmatch(r"(-?[\d.]+)(?:\s*(?:-|to)\s*(-?[\d.]+))?", c)
        assert m, c
        return (float(m[1]), float(m[2] or m[1]))

    rows = []
    for ln in lines:
        cells = [c.strip().strip("*") for c in ln.strip().strip("|").split("|")]
        rows.append((cells[0], cells[1], [span(c) for c in cells[2:]]))
    return rows


def test_the_cost_table_subtotals_and_totals_are_the_sums_of_its_rows():
    rows = _cost_rows()
    by = {name: cols for name, _, cols in rows}
    h200 = next(i for i, (name, _, _) in enumerate(rows) if name.startswith("H200 total"))

    def total(names_cols) -> list[tuple[float, float]]:
        cols = list(names_cols)
        return [(round(sum(c[j][0] for c in cols), 1), round(sum(c[j][1] for c in cols), 1)) for j in range(5)]

    for phase in ("1", "2"):
        parts = [c for n, p, c in rows[:h200] if p == phase and "subtotal" not in n]
        assert total(parts) == by[f"Phase {phase} subtotal (H200)"], phase
    assert total([by["Phase 1 subtotal (H200)"], by["Phase 2 subtotal (H200)"]]) == rows[h200][2]
    assert total(c for _, _, c in rows[h200:-1])[4] == by["All in"][4]  # $: the H200, the dry run and storage
