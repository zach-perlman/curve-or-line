"""Every Gemma-4-31B-it job spec mirrors its Qwen3.6-27B twin, so a reader can skip the Gemma specs: the two parsed
YAMLs must be equal once Gemma's names are written as Qwen's (on both sides: some prose names both models), apart
from the keys in ALLOWED.
YAML comments are not compared (the parser drops them). A new difference fails here until it is listed in ALLOWED
with its reason; run `pytest -s tests/test_spec_twins.py` to print the list."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "jobs"
GEMMA, QWEN = "gemma4_31b_it", "qwen36"
# Gemma's names -> Qwen's: file and run ids, model keys, prose
RENAME = (("gemma4_31b_it", "qwen36"), ("gemma-4-31b-it", "qwen3.6-27b"), ("Gemma-4-31B-it", "Qwen3.6-27B"))
# Twins whose file names do not follow the rule: Gemma file -> Qwen file
NAMED = {"exp00_sanity/gemma4_31b_it.yaml": "exp00_sanity/qwen36_27b.yaml"}

# The allowed differences: (spec glob relative to jobs/, dotted key, reason). Everything else must be equal.
ALLOWED: tuple[tuple[str, str, str], ...] = (
    ("*", "model", "the model key (checked below: gemma-4-31b-it vs qwen3.6-27b)"),
    ("*", "gpu_gb", "Gemma's weights are larger (58 vs 52 GiB): its own peak memory"),
    ("*", "question", "the model described in words (dense softmax vs hybrid gated-DeltaNet, 'thinking off')"),
    ("exp00_sanity/*", "id", "the Qwen sanity spec is named qwen36_27b, not qwen36"),
    ("exp01_known_curves/*", "n.layers", "layer count in prose: 32 of 60 (Gemma) vs 32 of 64 (Qwen)"),
    ("exp10_harvest/budget_digitfree_*", "layer_rule", "names the model's own budget harvest"),
    ("exp10_harvest/lists_*", "controls", "the lookup-control harvest runs on Qwen3.6-27B only"),
    ("exp12_steer/*_confirm.yaml", "params.layer", "Gate C: each model's layer from its own pick"),
    ("exp12_steer/*_confirm.yaml", "pilot_history", "Gate C: each model's own pick run"),
    ("exp12_steer/*_confirm.yaml", "deviations", "Gate C: each confirm written and dated on its own"),
    ("exp0[78]_*/measure_*", "params.deployed", "each model card's own sampling (sample.CARD_SAMPLING)"),
    (
        "exp12_steer/*_confirm*.yaml",
        "params.sampled.bs",
        "the sampled check's batch: Gemma's KV is ~4x Qwen's per token",
    ),
)


def _rename(x: Any) -> Any:
    """Gemma's names swapped for Qwen's, recursively."""
    if isinstance(x, str):
        for a, b in RENAME:
            x = x.replace(a, b)
        return x
    if isinstance(x, dict):
        return {_rename(k): _rename(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_rename(v) for v in x]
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


def _allowed(rel: str, key: str) -> bool:
    return any(Path(rel).match(glob) and (key == k or key.startswith(k + ".")) for glob, k, _ in ALLOWED)


def _twins() -> list[tuple[str, str]]:
    pairs = []
    for g in sorted(JOBS.rglob(f"*{GEMMA}*.yaml")):
        rel = g.relative_to(JOBS).as_posix()
        pairs.append((rel, NAMED.get(rel, rel.replace(GEMMA, QWEN))))
    return pairs


TWINS = _twins()


def test_the_allowed_differences_are_listed():
    print("\nGemma-4-31B-it specs may differ from their Qwen3.6-27B twins only in:")
    for glob, key, why in ALLOWED:
        print(f"  jobs/{glob:38s} {key:14s} {why}")
    assert len(TWINS) >= 30  # every rung's chain on both models, the gates, sanity and months


@pytest.mark.parametrize(("gemma", "qwen"), TWINS, ids=[g for g, _ in TWINS])
def test_every_gemma_spec_mirrors_its_qwen_twin(gemma, qwen):
    assert (JOBS / qwen).exists(), f"jobs/{gemma} has no Qwen3.6-27B twin jobs/{qwen}"
    g = yaml.safe_load((JOBS / gemma).read_text())
    q = yaml.safe_load((JOBS / qwen).read_text())
    assert (g["model"], q["model"]) == ("gemma-4-31b-it", "qwen3.6-27b"), gemma
    unexpected = [k for k in _diffs(_rename(g), _rename(q)) if not _allowed(gemma, k)]  # both: prose names both
    assert not unexpected, f"jobs/{gemma} differs from jobs/{qwen} at {unexpected}: mirror it, or add it to ALLOWED"
