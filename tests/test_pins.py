"""Reproducibility pins (review 6): every model load passes use_kernels=False (transformers >= 5.25 would fetch Hub
kernels at load time, code no pin covers), and vLLM's venv is installed from a lock of exact versions."""

from __future__ import annotations

import importlib
import re
from pathlib import Path
from typing import Any

import tiny

from curveline import models

ROOT = Path(__file__).resolve().parents[1]


def test_every_model_load_disables_hub_kernels(monkeypatch):
    seen: list[dict[str, Any]] = []

    class Fake:
        @staticmethod
        def from_pretrained(repo: str, **kw: Any) -> Any:
            seen.append(kw)
            return tiny.model("llama")

    # the module models._from_pretrained imports now (transformers may have swapped its sys.modules entry since)
    monkeypatch.setattr(importlib.import_module("transformers"), "AutoModelForCausalLM", Fake)
    monkeypatch.setattr(models, "tokenizer", lambda spec: "tok")
    _, tok, spec = models.load("qwen3.5-0.8b", device="cpu")
    assert tok == "tok" and spec.revision and seen[-1]["use_kernels"] is False and seen[-1]["revision"] == spec.revision
    models._from_pretrained(spec, {"use_kernels": True})  # a caller cannot turn them back on
    assert seen[-1]["use_kernels"] is False


def test_no_model_is_loaded_around_models_from_pretrained():
    """Grep: the only from_pretrained calls in src/ and scripts/ are the tokenizer's and models._from_pretrained's, so
    LOAD_KWARGS reach every model this repo loads (the guard scorer and exp scripts go through models.load)."""
    calls = []
    for path in sorted([*(ROOT / "src").rglob("*.py"), *(ROOT / "scripts").glob("*.py")]):
        for line in path.read_text().splitlines():
            if ".from_pretrained(" in line:
                calls.append((path.relative_to(ROOT).as_posix(), line.strip()))
    assert calls == [
        ("src/curveline/models.py", "tok = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)"),
        ("src/curveline/models.py", "return cls.from_pretrained(spec.repo, **kwargs)"),
    ], calls


def test_vllm_venv_installs_exactly_the_lock():
    makefile = (ROOT / "Makefile").read_text()
    version = re.search(r"^VLLM_VERSION \?= (\S+)$", makefile, re.MULTILINE)
    assert version is not None and "uv pip sync $(VLLM_LOCK)" in makefile and 'uv pip install "vllm' not in makefile
    lock = (ROOT / "configs" / "vllm.lock.txt").read_text().splitlines()
    reqs = [line for line in lock if line.strip() and not line.lstrip().startswith("#")]
    assert reqs and all(re.fullmatch(r"[A-Za-z0-9_.-]+(\[[^]]+\])?==[^\s=]+", r) for r in reqs), reqs
    pinned = dict(r.split("==") for r in reqs)
    assert pinned["vllm"] == version.group(1) and {"torch", "transformers", "triton", "tokenizers"} <= set(pinned)
