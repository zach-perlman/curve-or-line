"""Unsteered sampling through vLLM in its own venv (.venv-vllm): JSONL requests in, JSONL samples out.

Conventions
- Prompts are rendered by chat.render and encoded by chat.encode in the main env, and vLLM gets the token ids: the
  template, thinking-off block, prefill and BOS are exactly those of the hooked runs (vLLM applies no template and adds
  no special tokens).
- scripts/sample_vllm.py (vllm + stdlib only) runs in .venv-vllm with prefix caching OFF, plain temperature sampling
  (top_p 1, top_k off, no presence penalty, the checkpoint's generation_config ignored) and one seed per request. The
  model cards' settings (CARD_SAMPLING) are used only for the measure runs' secondary "deployed behaviour" pass and the
  day-1 sampling check, never for levels or verdicts (docs/DECISIONS.md). Seeds fix the random draws,
  but batching can still shift the numbers slightly; VLLM_BATCH_INVARIANT=1 aborts on gated-DeltaNet models, so it is
  not used.
- Request rows: {"id", "prompt" (the rendered text, for reading), "prompt_ids"}. Sample rows: {"id", "samples",
  "finish_reasons", "n_tokens"}. Both files stay in the run dir (completions are never committed).
- Qwen3Guard-Gen-0.6B (refusal scorer) is models.MODELS[models.GUARD] (GUARD here): `make prefetch
  MODEL=qwen3guard-gen-0.6b` pins it; pin() falls back to the Hub's current commit when it is not pinned yet.
- GPU share: vLLM's gpu_memory_utilization defaults to the job's declared gpu_gb over the card's total
  (curveline.gpu.vllm_utilization; run.py exports gpu_gb), so a vLLM job sharing the card with a lanes neighbour takes
  what its spec declared; with no gpu_gb it is 0.85 and the job runs alone.
- `uv run python -m curveline.sample smoke [MODEL]` sends one request through the exact arguments exp07/exp08 use
  (output in cache/vllm_smoke/); `make vllm-smoke` runs it on Qwen3.5-0.8B.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from curveline import chat, gpu, io, models
from curveline.models import ModelSpec
from curveline.tasks.base import Item

ROOT = Path(__file__).resolve().parents[2]
VLLM_PYTHON = ROOT / ".venv-vllm" / "bin" / "python"
SCRIPT = ROOT / "scripts" / "sample_vllm.py"
GUARD = models.MODELS[models.GUARD]
OUR_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "presence_penalty": 0.0}  # every measured rate
# The model cards' recommended sampling (Qwen3.8 and Qwen3.6: non-thinking mode; min_p 0, vLLM's default): deployed
# behaviour, reported beside ours only
CARD_SAMPLING = {
    "qwen3.8-27b": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
    "qwen3.6-27b": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
    "gemma-4-31b-it": {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "presence_penalty": 0.0},
    # Nanbeige4.3-33B's card (README at the pin) gives no non-thinking setting: its "reasoning and chat tasks" row
    # (temperature 0.6, top_p 0.95; no top_k or presence penalty named); the agentic row is temperature 1.0
    "nanbeige4.3-33b": {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "presence_penalty": 0.0},
}


def pin(spec: ModelSpec) -> ModelSpec:
    """spec with a revision: its own, else configs/revisions.json (by key), else the Hub's current commit (network on
    the box; the caller records it in the run dir)."""
    if spec.revision is not None:
        return spec
    revision = models.revisions().get(spec.key)
    if revision is None:
        from huggingface_hub import HfApi

        revision = HfApi().model_info(spec.repo).sha
    if not revision:
        raise ValueError(f"no revision for {spec.repo}")
    return replace(spec, revision=revision)


def tokenizer_for(key: str) -> tuple[Any, ModelSpec]:
    """(tokenizer, pinned spec) of a registry model without loading its weights (vLLM needs the GPU memory)."""
    spec = models.pinned(key)
    if spec.revision is None:
        raise ValueError(f"{key} is not pinned: run `make prefetch MODEL={key}` first")
    return models.tokenizer(spec), spec


def request(tok: Any, spec: ModelSpec, rid: str, text: str) -> dict:
    """One request row: the rendered text and its token ids as the model reads them."""
    return {"id": rid, "prompt": text, "prompt_ids": chat.encode(tok, spec, text)}


def requests_for(tok: Any, spec: ModelSpec, items: Sequence[Item]) -> list[dict]:
    """Request rows for items, rendered by chat.render (thinking off, prefill) and encoded by chat.encode."""
    return [request(tok, spec, it.id, chat.render(tok, spec, it)) for it in items]


def write_requests(path: str | Path, rows: Sequence[dict]) -> Path:
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate request ids")
    return io.write_jsonl(path, rows)


def read_samples(path: str | Path, ids: Sequence[str] | None = None) -> dict[str, list[str]]:
    """{request id: samples}; with ids, every request must be answered."""
    out = {r["id"]: list(r["samples"]) for r in io.read_jsonl(path)}
    missing = [i for i in ids or () if i not in out]
    if missing:
        raise ValueError(f"{len(missing)} requests have no samples in {path}, e.g. {missing[:3]}")
    return out


DEPLOYED_KNOBS = ("temperature", "top_p", "top_k", "presence_penalty")


def deployed_params(cfg: dict[str, Any] | None, smoke: bool = False) -> dict[str, Any] | None:
    """A measure run's params.deployed (the secondary "deployed behaviour" pass: {rows, n_samples, temperature, top_p,
    top_k, presence_penalty}, the model card's sampling) checked and filled: None when off; a smoke run takes 2 rows x
    at most 4 samples."""
    if not cfg:
        return None
    missing = [k for k in ("rows", *DEPLOYED_KNOBS) if k not in cfg]
    if missing:
        raise ValueError(f"params.deployed needs {missing}")
    out = {"n_samples": 20, **cfg}
    if smoke:
        out.update(rows=min(int(out["rows"]), 2), n_samples=min(int(out["n_samples"]), 4))
    return out


def deployed_subset(items: Sequence[Item], rows: int, seed: int) -> list[Item]:
    """The deployed pass's items: `rows` of them, a seeded subset in their run order."""
    import numpy as np

    pick = np.random.default_rng(seed).permutation(len(items))[: int(rows)]
    return [items[int(i)] for i in sorted(pick)]


def run_command(cmd: list[str]) -> None:
    """The one place a subprocess starts (tests replace it with a fake vLLM); without PYTORCH_CUDA_ALLOC_CONF
    (gpu.vllm_env)."""
    subprocess.run(cmd, check=True, env=gpu.vllm_env(dict(os.environ)))


def run_vllm(
    model: str | ModelSpec,
    requests_path: str | Path,
    out_path: str | Path,
    *,
    n: int,
    temperature: float,
    max_tokens: int,
    seed: int,
    max_model_len: int = 8192,
    gpu_memory_utilization: float | None = None,
    top_p: float = 1.0,
    top_k: int = 0,
    presence_penalty: float = 0.0,
) -> dict[str, list[str]]:
    """Sample n continuations per request with vLLM (.venv-vllm) and read them back: {request id: samples}.
    gpu_memory_utilization None: the job's declared share (curveline.gpu.vllm_utilization). top_p / top_k /
    presence_penalty: off unless passed (CARD_SAMPLING's deployed-behaviour pass)."""
    spec = models.pinned(model) if isinstance(model, str) else model
    if spec.revision is None:
        raise ValueError(f"{spec.key} has no pinned revision")
    if gpu_memory_utilization is None:
        gpu_memory_utilization = gpu.vllm_utilization()
    cmd = [
        str(VLLM_PYTHON),
        str(SCRIPT),
        "--model",
        spec.repo,
        "--revision",
        spec.revision,
        "--requests",
        str(requests_path),
        "--out",
        str(out_path),
        "--n",
        str(n),
        "--temperature",
        str(temperature),
        "--max-tokens",
        str(max_tokens),
        "--seed",
        str(seed),
        "--dtype",
        spec.dtype,
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--top-p",
        str(top_p),
        "--top-k",
        str(top_k),
        "--presence-penalty",
        str(presence_penalty),
    ]
    run_command(cmd)
    return read_samples(out_path, [r["id"] for r in io.read_jsonl(requests_path)])


def sample_rows(
    model: str | ModelSpec, rows: Sequence[dict], run_dir: Path, name: str, **kwargs: Any
) -> dict[str, list[str]]:
    """write_requests + run_vllm into run_dir/<name>_requests.jsonl and run_dir/<name>_samples.jsonl."""
    req = write_requests(run_dir / f"{name}_requests.jsonl", rows)
    return run_vllm(model, req, run_dir / f"{name}_samples.jsonl", **kwargs)


def smoke(key: str = "qwen3.5-0.8b", out_dir: Path = ROOT / "cache" / "vllm_smoke") -> dict[str, list[str]]:
    """One request ("The capital of France is", 2 samples, 8 tokens) through run_vllm's exact arguments."""
    tok, spec = tokenizer_for(key)
    req = write_requests(out_dir / "requests.jsonl", [request(tok, spec, "smoke", "The capital of France is")])
    out = run_vllm(spec, req, out_dir / "samples.jsonl", n=2, temperature=1.0, max_tokens=8, seed=0)
    print(f"vLLM smoke on {key}@{spec.revision}: {out['smoke']}")
    return out


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2 or sys.argv[1] != "smoke":
        raise SystemExit("usage: python -m curveline.sample smoke [MODEL]")
    smoke(sys.argv[2] if len(sys.argv) > 2 else "qwen3.5-0.8b")
