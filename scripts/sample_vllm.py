"""Unsteered sampling with vLLM: JSONL requests in, JSONL samples out. Runs in .venv-vllm (vllm + stdlib only).

    .venv-vllm/bin/python scripts/sample_vllm.py --model Qwen/Qwen3.8-27B --revision <sha> --requests in.jsonl \
        --out out.jsonl --n 20 --temperature 1.0 --max-tokens 64 --seed 0

Called by curveline.sample.run_vllm. Requests carry token ids rendered and encoded in the main env, so vLLM applies no
chat template and adds no special tokens. Prefix caching is OFF (hybrid models cache state only on a block grid); the
checkpoint's generation_config is ignored (plain temperature sampling: top_p 1, top_k off, no presence penalty, unless
--top-p / --top-k / --presence-penalty are given: the measure runs' secondary "deployed behaviour" pass at the model
card's settings); multimodal checkpoints run text-only (language_model_only: no vision encoder, no dummy-image
profiling).

Seeds: every request has its own seed (from the run seed and its id; vLLM gives its n samples seed, seed+1, ...), so
its random draws do not depend on the other requests. Its logits still can: the numerics of a forward pass change with
what vLLM batches it with, so a rerun reproduces samples only up to that. vLLM's batch-invariant mode would remove this,
but VLLM_BATCH_INVARIANT=1 aborts at startup on gated-DeltaNet models (vllm issue #42960; checked for v0.34.0): do not
set it for the Qwen3.5/3.6/3.8 runs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any


def request_seed(seed: int, rid: str) -> int:
    """Per-request sampling seed from the run seed and the request id."""
    return (seed * 1_000_003 + zlib.crc32(rid.encode("utf-8"))) % (2**31 - 1)


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: Sequence[dict]) -> None:
    """Atomic: a temporary file next to `path`, renamed into place."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def sample(
    llm: Any,
    params_cls: Any,
    rows: Sequence[dict],
    *,
    n: int,
    temperature: float,
    max_tokens: int,
    seed: int,
    top_p: float = 1.0,
    top_k: int = 0,
    presence_penalty: float = 0.0,
) -> list[dict]:
    """One output row per request: its n samples, finish reasons and token counts."""
    prompts = [{"prompt_token_ids": list(r["prompt_ids"])} for r in rows]
    params = [
        params_cls(
            n=n, temperature=temperature, top_p=top_p, top_k=top_k, presence_penalty=presence_penalty,
            max_tokens=max_tokens, seed=request_seed(seed, r["id"]),
        )  # top_k=0 is "off" (vLLM 0.34 still accepts -1 but prefers 0)
        for r in rows
    ]  # fmt: skip
    outs = llm.generate(prompts, params)
    return [
        {
            "id": r["id"],
            "samples": [c.text for c in o.outputs],
            "finish_reasons": [c.finish_reason for c in o.outputs],
            "n_tokens": [len(c.token_ids) for c in o.outputs],
        }
        for r, o in zip(rows, outs, strict=True)
    ]


def engine_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """vllm.LLM arguments: pinned revision, no prefix caching, vLLM's own sampling defaults, text only.

    language_model_only is an EngineArgs field in vLLM 0.34.0 (LLM passes it through); it skips the vision encoder of
    multimodal checkpoints (Qwen3.5/3.6/3.8, Gemma 4) and is ignored for text-only ones (Qwen3-8B, Qwen3Guard).
    Do not set VLLM_BATCH_INVARIANT=1 in the environment: it aborts at startup on gated-DeltaNet models.
    max_num_seqs is explicit: vLLM's default (1024 on an H200) needs one Mamba cache block per sequence on the
    gated-DeltaNet models (Qwen3.5/3.6), more than a small GPU share holds (the dry run's 0.8B at 8 GB had 306), so
    the engine refused to start; `engine` halves it until the engine starts.
    """
    return {
        "model": args.model,
        "revision": args.revision,
        "tokenizer_revision": args.revision,
        "dtype": args.dtype,
        "seed": args.seed,
        "enable_prefix_caching": False,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_num_seqs": args.max_num_seqs,
        "generation_config": "vllm",
        "language_model_only": True,
    }


MIN_NUM_SEQS = 32  # below this, a failed start is not about the Mamba cache: re-raise


def start(args: argparse.Namespace, llm_cls: Callable[..., Any]) -> Any:
    """llm_cls(**engine_kwargs(args)), halving args.max_num_seqs after each failed start down to MIN_NUM_SEQS (the
    engine core's own error, e.g. "max_num_seqs (256) exceeds available Mamba cache blocks (180)", is raised in its
    child process, so the parent only sees that initialisation failed). The value that started is printed."""
    while True:
        try:
            llm = llm_cls(**engine_kwargs(args))
        except RuntimeError:
            if args.max_num_seqs // 2 < MIN_NUM_SEQS:
                raise
            args.max_num_seqs //= 2
            print(f"vLLM engine failed to start; retrying with max_num_seqs {args.max_num_seqs}", file=sys.stderr)
            continue
        print(f"vLLM engine started with max_num_seqs {args.max_num_seqs}", file=sys.stderr)
        return llm


def engine(args: argparse.Namespace) -> tuple[Any, Any]:
    from vllm import LLM, SamplingParams  # pyright: ignore[reportMissingImports]

    return start(args, LLM), SamplingParams


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Sample n continuations per request with vLLM (prefix caching off).")
    ap.add_argument("--model", required=True, help="Hugging Face repo")
    ap.add_argument("--revision", required=True, help="pinned commit")
    ap.add_argument("--requests", required=True, help="JSONL rows {id, prompt_ids, ...}")
    ap.add_argument("--out", required=True, help="JSONL rows {id, samples, finish_reasons, n_tokens}")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--temperature", type=float, required=True)
    ap.add_argument("--max-tokens", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-num-seqs", type=int, default=256, help="halved until the engine starts (engine_kwargs)")
    return ap.parse_args(argv)


def main(
    argv: Sequence[str] | None = None, engine_fn: Callable[[argparse.Namespace], tuple[Any, Any]] = engine
) -> None:
    args = parse_args(argv)
    rows = read_jsonl(args.requests)
    llm, params_cls = engine_fn(args)
    out = sample(
        llm, params_cls, rows, n=args.n, temperature=args.temperature, max_tokens=args.max_tokens, seed=args.seed,
        top_p=args.top_p, top_k=args.top_k, presence_penalty=args.presence_penalty,
    )  # fmt: skip
    write_jsonl(args.out, out)
    print(f"{len(out)} requests x {args.n} samples -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
