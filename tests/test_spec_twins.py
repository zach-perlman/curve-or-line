"""Every Gemma-4-31B-it and Nanbeige4.3-33B job spec mirrors its Qwen3.8-27B twin, so a reader can skip them: the two
parsed YAMLs must be equal once the twin's names are written as Qwen's (on both sides: some prose names several models),
apart from the keys in that model's ALLOWED.
YAML comments are not compared (the parser drops them). A new difference fails here until it is listed in ALLOWED
with its reason; run `pytest -s tests/test_spec_twins.py` to print the lists. Nanbeige has twins of the phase-1 path
(sanity, the bins checks, confidence and refusal, months) and of the budget chain, none for the parked sycophancy rung
or for lists."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "jobs"
QWEN = "qwen38"
GEMMA_NAMES = (("gemma4_31b_it", "qwen38"), ("gemma-4-31b-it", "qwen3.8-27b"), ("Gemma-4-31B-it", "Qwen3.8-27B"))
NANBEIGE_NAMES = (("nanbeige43_33b", "qwen38"), ("nanbeige4.3-33b", "qwen3.8-27b"), ("Nanbeige4.3-33B", "Qwen3.8-27B"))
# The allowed differences: (spec glob relative to jobs/, dotted key, reason). Everything else must be equal.
COMMON: tuple[tuple[str, str, str], ...] = (
    ("*", "model", "the model key (checked below)"),
    ("exp00_sanity/*", "id", "the Qwen sanity spec is named qwen38_27b, not qwen38"),
    ("exp12_steer/*_confirm.yaml", "params.layer", "Gate C: each model's layer from its own pick"),
    ("exp12_steer/*_confirm.yaml", "pilot_history", "Gate C: each model's own pick run"),
    ("exp12_steer/*_confirm.yaml", "deviations", "Gate C: each confirm written and dated on its own"),
    ("exp0[78]_*/measure_*", "params.deployed", "each model card's own sampling (sample.CARD_SAMPLING)"),
)
TWIN_MODELS: dict[str, dict[str, Any]] = {
    "gemma4_31b_it": {
        "key": "gemma-4-31b-it",
        # Gemma's names -> Qwen's: file and run ids, model keys, prose
        "rename": GEMMA_NAMES,
        "allowed": (
            *COMMON,
            ("*", "gpu_gb", "Gemma's weights are larger (58 vs 52 GiB): its own peak memory"),
            ("*", "question", "the model described in words (dense softmax vs hybrid gated-DeltaNet, 'thinking off')"),
            ("exp01_known_curves/*", "n.layers", "layer count in prose: 32 of 60 (Gemma) vs 32 of 64 (Qwen)"),
            ("exp10_harvest/budget_digitfree_*", "layer_rule", "names the model's own budget harvest"),
            ("exp10_harvest/lists_*", "controls", "the lookup-control harvest runs on Qwen3.8-27B only"),
            (
                "exp12_steer/*_confirm*.yaml",
                "params.sampled.bs",
                "the sampled check's batch: Gemma's KV is ~4x Qwen's per token",
            ),
        ),
        "min_twins": 30,  # every rung's chain, the gates, sanity and months
    },
    "nanbeige43_33b": {
        "key": "nanbeige4.3-33b",
        # Nanbeige's names -> Qwen's, and Gemma's too: Qwen's prose names Gemma where Nanbeige's names Nanbeige (the
        # other Gate B model, exp03)
        "rename": (*NANBEIGE_NAMES, *GEMMA_NAMES),
        "allowed": (
            *COMMON,
            (
                "*",
                "gpu_gb",
                "Nanbeige's weights are larger (61.7 vs 52 GiB): Qwen's value + 10 GiB (memory.py estimates)",
            ),
            ("*", "question", "the model described in words (dense softmax vs hybrid gated-DeltaNet, 'thinking off')"),
            ("exp01_known_curves/*", "n.layers", "layer count in prose: 32 of 52 (Nanbeige) vs 32 of 64 (Qwen)"),
            ("exp10_harvest/budget_digitfree_*", "layer_rule", "names the model's own budget harvest"),
            ("explore/failure_screen2_*", "params.fallback_A", "screen 1's S2 fired F1 on Nanbeige only (binary A)"),
            ("explore/failure_screen2_*", "params.task_params.formats", "the binary fallback's re-screen formats"),
            ("explore/failure_screen2_*", "deviations", "the 2026-12-14 F1 carry-over is Nanbeige's own"),
        ),
        "min_twins": 31,  # sanity, the two bins checks, confidence, refusal, months and the budget chain
    },
    "ling32_air": {
        "key": "ling-3.2-air",
        # Ling's names -> Qwen's (third model, 2026-12-15: the FINAL SCREENING specs only)
        "rename": (("ling32_air", "qwen38"), ("ling-3.2-air", "qwen3.8-27b"), ("Ling-3.2-air", "Qwen3.8-27B")),
        "allowed": (
            *COMMON,
            ("*", "gpu_gb", "Ling's FP8 decoder is 116.7 GiB of the 140 GiB card: the room after the plan's headroom"),
            ("*", "question", "the model described in words"),
            ("exp00_sanity/*", "hypotheses", "Ling's own self-test layers (KDA dense / sparse, gated MLA) and markers"),
            ("exp00_sanity/*", "why_it_matters", "Ling's own failure modes (FP8 native decoder, OBSERVATION role)"),
            ("exp00_sanity/*", "params", "Ling's own self-test layers and thinking marker"),
            ("exp00_sanity/*", "controls", "Ling's own template checks"),
            ("exp00_sanity/*", "n", "Ling's own self-test layer count"),
        ),
        "min_twins": 3,  # sanity, the final screen and its agreement job
    },
}
# Twins whose file names do not follow the rule: twin file -> Qwen file
NAMED = {f"exp00_sanity/{m}.yaml": "exp00_sanity/qwen38_27b.yaml" for m in TWIN_MODELS}


def _rename(x: Any, names: tuple[tuple[str, str], ...]) -> Any:
    """The twin's names swapped for Qwen's, recursively."""
    if isinstance(x, str):
        for a, b in names:
            x = x.replace(a, b)
        return x
    if isinstance(x, dict):
        return {_rename(k, names): _rename(v, names) for k, v in x.items()}
    if isinstance(x, list):
        return [_rename(v, names) for v in x]
    return x


def _diffs(a: Any, b: Any, path: str = "") -> list[str]:
    """Dotted keys where a and b differ (dicts by key; a list differs as one value)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            p = f"{path}.{k}" if path else str(k)
            out += [p] if k not in a or k not in b else _diffs(a[k], b[k], p)
        return out
    return [] if a == b else [path]


def _allowed(model: str, rel: str, key: str) -> bool:
    return any(
        Path(rel).match(glob) and (key == k or key.startswith(k + ".")) for glob, k, _ in TWIN_MODELS[model]["allowed"]
    )


def _twins() -> list[tuple[str, str, str]]:
    pairs = []
    for model in TWIN_MODELS:
        for g in sorted(JOBS.rglob(f"*{model}*.yaml")):
            rel = g.relative_to(JOBS).as_posix()
            pairs.append((model, rel, NAMED.get(rel, rel.replace(model, QWEN))))
    return pairs


TWINS = _twins()


def test_the_allowed_differences_are_listed():
    for model, cfg in TWIN_MODELS.items():
        print(f"\n{cfg['key']} specs may differ from their Qwen3.8-27B twins only in:")
        for glob, key, why in cfg["allowed"]:
            print(f"  jobs/{glob:38s} {key:14s} {why}")
        assert sum(m == model for m, _, _ in TWINS) >= cfg["min_twins"]


@pytest.mark.parametrize(("model", "twin", "qwen"), TWINS, ids=[t for _, t, _ in TWINS])
def test_every_twin_spec_mirrors_its_qwen_twin(model, twin, qwen):
    assert (JOBS / qwen).exists(), f"jobs/{twin} has no Qwen3.8-27B twin jobs/{qwen}"
    t = yaml.safe_load((JOBS / twin).read_text())
    q = yaml.safe_load((JOBS / qwen).read_text())
    assert (t["model"], q["model"]) == (TWIN_MODELS[model]["key"], "qwen3.8-27b"), twin
    names = TWIN_MODELS[model]["rename"]
    unexpected = [k for k in _diffs(_rename(t, names), _rename(q, names)) if not _allowed(model, twin, k)]
    assert not unexpected, f"jobs/{twin} differs from jobs/{qwen} at {unexpected}: mirror it, or add it to ALLOWED"
