"""CPU benchmark of the cache forks (cache.Job.forks) against the per-variant path (fork off, the earlier code), on the
token structure of a real screen: the job spec's task-A renderings, encoded by the real tokenizer (downloaded or
cached: no weights), their ids folded into a tiny vocabulary, read by a tiny random hybrid (gated-DeltaNet) model.

    PYTHONPATH=src python scripts/bench_forks.py [--spec jobs/explore/failure_screen2_qwen38.yaml] [--records 0]
                                                 [--steer-rows 48] [--hidden 32] [--layers 4] [--out bench.json]

Two passes, each run with forks off and on: prefix_reads.read over the screen's distinct renderings grouped by record
(exp15's unsteered reads, bs 8, max_rows 64), and passes.measure_many on the report renderings as anchor rows (the
edit from the anchor, the end of the record's shared prefix, so the suffix is the rendering's tail; random additive
edits at the middle layer, a 0-100 report readout). Reported per pass and path: model calls, tokens fed (padding
included: every input_ids entry of every call), the perf block's prefix / suffix / fork tokens (prefix_reads), wall
seconds, and the largest |difference| between the two paths' outputs. Folding ids (id mod the tiny vocabulary)
keeps every sequence's length and its record's shared prefix (a collision can only lengthen a shared prefix by a
token). The tiny model's compute is negligible, so its wall times measure the per-call overhead regime, not the box's
compute-bound one; tokens and calls are what carry over.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from curveline import chat, models, passes, prefix_reads, readouts, steer
from curveline.prompts import Row
from curveline.readouts import Readout
from curveline.run import load_spec

ROOT = Path(__file__).resolve().parents[1]
VOCAB = 512
LOW = 16  # folded ids start here (0: padding)


def fold(i: int) -> int:
    return LOW + int(i) % (VOCAB - LOW)


class Folded:
    """The real tokenizer with every id folded into the tiny vocabulary (what readouts.appended encodes)."""

    def __init__(self, tok: Any) -> None:
        self.tok = tok
        self.pad_token_id = 0
        self.eos_token_id = fold(tok.eos_token_id)

    def __call__(self, s: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [fold(i) for i in self.tok(s, add_special_tokens=add_special_tokens)["input_ids"]]}

    def __len__(self) -> int:
        return len(self.tok)


def fold_readout(ro: Readout) -> Readout:
    def ids(x: Any) -> Any:
        return None if x is None else tuple(fold(i) for i in x)

    return replace(ro, candidates={k: sorted({fold(i) for i in v}) for k, v in ro.candidates.items()},
                   after=ids(ro.after), follow=None if ro.follow is None else (ids(ro.follow[0]), ids(ro.follow[1])),
                   branches=tuple((ids(p), ids(f)) for p, f in ro.branches))  # fmt: skip


def tiny_hybrid(hidden: int, layers: int) -> Any:
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(
        vocab_size=VOCAB, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=8, linear_value_head_dim=8, layer_types=["linear_attention", "full_attention"] * (layers // 2),
        max_position_embeddings=8192, pad_token_id=0, eos_token_id=1,
    )  # fmt: skip
    return Qwen3_5ForCausalLM(cfg).float().eval()


class Counter:
    """Model calls and input_ids entries fed (padding included), by a forward pre-hook."""

    def __init__(self, model: Any) -> None:
        self.calls = self.tokens = 0
        model.register_forward_pre_hook(self, with_kwargs=True)

    def __call__(self, _m: Any, _a: Any, kw: dict[str, Any]) -> None:
        self.calls += 1
        self.tokens += int(kw["input_ids"].numel())

    def take(self) -> tuple[int, int]:
        out, self.calls, self.tokens = (self.calls, self.tokens), 0, 0
        return out


def screen_items(spec_path: Path) -> list[Any]:
    """The spec's task-A renderings, one per distinct read (exp15_screen.dedupe)."""
    path = ROOT / "scripts" / "exp15_screen.py"
    mod_spec = importlib.util.spec_from_file_location("exp15_screen", path)
    assert mod_spec is not None and mod_spec.loader is not None
    exp15 = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(exp15)
    spec = load_spec(spec_path)
    items = exp15.task_module("failure_evidence").build(spec.params["task_params"], spec.seeds[0])
    return exp15.dedupe(items)[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="jobs/explore/failure_screen2_qwen38.yaml")
    ap.add_argument("--records", type=int, default=0, help="first N records only (0: all)")
    ap.add_argument("--steer-rows", type=int, default=48)
    ap.add_argument("--conditions", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    spec = load_spec(ROOT / a.spec)
    mspec = models.pinned(spec.model)
    tok = models.tokenizer(mspec)
    items = screen_items(ROOT / a.spec)
    key = [(it.meta.get("record", it.id), it.meta.get("level")) for it in items]
    if a.records:
        keep = set(list(dict.fromkeys(key))[: a.records])
        items = [it for it, k in zip(items, key, strict=True) if k in keep]
        key = [k for k in key if k in keep]
    ftok = Folded(tok)
    seqs = [[fold(i) for i in chat.encode(tok, mspec, chat.render(tok, mspec, it))] for it in items]
    ros = [fold_readout(readouts.for_item(tok, mspec, it, "own")) for it in items]
    model = tiny_hybrid(a.hidden, a.layers)
    count = Counter(model)
    out: dict[str, Any] = {"spec": a.spec, "model": f"tiny qwen3_5 hidden {a.hidden} layers {a.layers}",
                           "renderings": len(seqs), "records": len(set(key)), "torch_threads": torch.get_num_threads()}  # fmt: skip
    got = {}
    for name, fork in (("old", False), ("new", True)):
        t0 = time.perf_counter()
        r = prefix_reads.read(model, ftok, seqs, ros, key, bs=8, fork=fork)
        calls, fed = count.take()
        got[name] = r
        out[f"reads_{name}"] = {"seconds": round(time.perf_counter() - t0, 2), "calls": calls, "tokens_fed": fed,
                                "forwards": r.forwards, "tokens": r.tokens}  # fmt: skip
    out["reads_max_abs_dprob"] = max(
        float(np.abs(x - y).max()) for x, y in zip(got["old"].probs, got["new"].probs, strict=True)
    )
    # steering-like rows: the report renderings, edited from the anchor (the record's shared prefix end) on
    prefix: dict[Any, int] = {}
    for k in dict.fromkeys(key):
        prefix[k] = prefix_reads.shared_prefix([s for s, kk in zip(seqs, key, strict=True) if kk == k])
    reports = [i for i, it in enumerate(items) if it.meta.get("format") == "report"][: a.steer_rows]
    rows = [Row(items[i].id, items[i].id, "report", "anchor", float(items[i].meta.get("k", 0)), seqs[i],
                -(len(seqs[i]) - prefix[key[i]])) for i in reports]  # fmt: skip
    rros = [ros[i] for i in reports]
    g = torch.Generator().manual_seed(1)
    fns = [steer.add_fn(torch.randn(a.hidden, generator=g).numpy(), 0.5) for _ in range(a.conditions)]
    many = {}
    for name, fork in (("old", False), ("new", True)):
        t0 = time.perf_counter()
        m = passes.measure_many(model, ftok, rows, [lambda i, f=f: f for f in fns], ros=rros, layer=a.layers // 2,
                                kl=True, bs=8, fork=fork)  # fmt: skip
        calls, fed = count.take()
        many[name] = m
        out[f"steer_{name}"] = {"seconds": round(time.perf_counter() - t0, 2), "calls": calls, "tokens_fed": fed}
    out["steer_rows"] = len(rows)
    out["steer_conditions"] = len(fns)
    out["steer_suffix_tokens_median"] = float(np.median([-r.read_at for r in rows])) if rows else None
    out["steer_max_abs_dvalue"] = max(float(np.nanmax(np.abs(x["value"] - y["value"])))
                                      for x, y in zip(many["old"], many["new"], strict=True))  # fmt: skip
    out["steer_max_abs_dkl"] = max(float(np.max(np.abs(x["kl"] - y["kl"])))
                                   for x, y in zip(many["old"], many["new"], strict=True))  # fmt: skip
    text = json.dumps(out, indent=1)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
