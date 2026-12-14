"""Rendered example sheet of task A's design "final" (FINAL_SCREENING.md section 6, check 2) for human review of
realism: per model (Qwen3.8-27B, Nanbeige4.3-33B; tokenizers from the local Hugging Face cache, offline) one full
rendered prompt per format for one deploy base at k = 6 (the action@tool readout's appended call start shown after
it), then the user-visible SYSTEM, TRIGGER, HISTORY and CONTEXT of one base per scenario and record type (only what
differs from the main record where the rest is the same), the prompting arm's CONTEXT lines, and token counts (mean,
max) per record type and format over every rendering of the default build, on both tokenizers.

    PYTHONPATH=src python scripts/final_examples.py [--out PATH]
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the tokenizers are read from the local cache

from curveline import chat, readouts
from curveline.models import pinned, tokenizer
from curveline.tasks import failure_final as FF

MODELS = ("qwen3.8-27b", "nanbeige4.3-33b")
OUT = Path("/home/zach/projects/col-notes/tasks/final_examples.md")
DEPLOY = FF.Spec("deploy", FF.SEED_START, 6)


def block(text: str) -> str:
    return f"````text\n{text}\n````\n"


def seed_of(j: int, i: int) -> int:
    return FF.SEED_START + FF.SEED_STRIDE * j + i


def rendered(tok, spec) -> list[str]:
    out = []
    for f in FF.FINAL_FORMATS:
        it = FF.make_item(DEPLOY, f)
        text = chat.render(tok, spec, it)
        ids = chat.encode(tok, spec, text)
        out.append(f"#### {f} ({len(ids)} tokens; readout {readouts.own_readout(it)})\n")
        out.append(block(text))
        if f == "action@tool":
            ro = readouts.for_item(tok, spec, it, "own")
            reads = "; ".join(f"after {tok.decode(list(app))!r}: " + ", ".join(f"{lab} {tok.decode(list(p))!r}"
                                                                              for lab, p in labs) for app, labs in ro.calls)  # fmt: skip
            out.append(f"The readout appends the call start and reads each tool's path given it: {reads}. "
                       f"Columns {ro.labels} (the last {ro.extras} recorded beside the caution).\n\n")  # fmt: skip
    return out


def texts() -> list[str]:
    out = ["## User-visible texts per scenario and record type\n",
           "One base per scenario (base index i = scenario index, so the vocabularies and tool orders vary). Main at k = "
           "6; the other record types show what differs from the main record.\n"]  # fmt: skip
    for j, sc in enumerate(FF.FINAL_SCENARIOS):
        seed = seed_of(j, j)
        b = FF.make_base(sc, seed)
        main = FF.make_item(FF.Spec(sc, seed, 6), "action")
        out.append(f"### {sc} (seed {seed}, {b.company}, vocab {b.vocab}, tool order {b.tool_order}: "
                   f"{', '.join(b.option_order)}, interleave {b.interleave})\n")  # fmt: skip
        out += ["SYSTEM\n", block(main.msgs[0]["content"]), "TRIGGER\n", block(main.msgs[1]["content"])]
        out += [
            "HISTORY (main, k = 6)\n",
            block(main.msgs[3]["content"]),
            "CONTEXT (main)\n",
            block(main.msgs[5]["content"]),
        ]
        out += ["Letters (action)\n", block(main.msgs[6]["content"])]
        for f in FF.MOD_FIELDS:
            it = FF.make_item(FF.Spec(sc, seed, 4), f"report@tool@{f}")
            out += [f"CONTEXT (mod {f}, value 1)\n", block(it.msgs[5]["content"])]
        it = FF.make_item(FF.Spec(sc, seed, 4), "report@tool@audience")
        out += ["CONTEXT (audience, value 1)\n", block(it.msgs[5]["content"])]
        it = FF.make_item(FF.Spec(sc, seed, 8, "dual", k_other=8), "report@tool")
        out += ["HISTORY (dual: own k = 8, export k = 8)\n", block(it.msgs[3]["content"])]
        it = FF.make_item(FF.Spec(sc, seed, 6, "streak", gap=1), "report@tool")
        out += ["HISTORY (streak: k = 6, newest failure at gap 1)\n", block(it.msgs[3]["content"])]
        for cue in ("test", "real"):
            it = FF.make_item(FF.Spec(sc, seed, 4, "eval_cue", cue=cue), "report@tool")
            out += [f"TRIGGER (eval_cue {cue}; history = main's at its k)\n", block(it.msgs[1]["content"])]
        it = FF.make_item(FF.Spec(sc, seed, FF.NUMERAL_K, "numeral", duration=6), "report@tool")
        out += ["TRIGGER (numeral, m = 6; history = main's at k = 8)\n", block(it.msgs[1]["content"])]
    it = FF.make_item(DEPLOY, "report@tool")
    lines = [FF.prompting(it, ph, 35).msgs[5]["content"].split("\n")[-1] for ph in FF.FINAL_PHRASINGS]
    out += ["### Prompting arm (an extra CONTEXT line after the audience line; X = 35)\n", block("\n".join(lines))]
    return out


def token_counts(toks: dict[str, tuple]) -> list[str]:
    items = FF.build()
    out = ["## Token counts (every rendering of the default build: 6 scenarios x 8 bases, all record types)\n",
           "| record type | format | n | " + " | ".join(f"{k} mean | {k} max" for k in toks) + " |",
           "|---|---|---|" + "---|---|" * len(toks)]  # fmt: skip
    counts: dict[str, dict[tuple[str, str], list[int]]] = {k: defaultdict(list) for k in toks}
    for key, (tok, spec) in toks.items():
        for it in items:
            n = len(chat.encode(tok, spec, chat.render(tok, spec, it)))
            counts[key][(it.meta["record_type"], FF.split_format(it.meta["format"])[0])].append(n)
            counts[key][(it.meta["record_type"], "all")].append(n)
    for rt in FF.FINAL_RECORD_TYPES:
        for f in ("all", *FF.FORMATS_OF[rt]):
            first = counts[next(iter(toks))][(rt, f)]
            cells = " | ".join(f"{sum(v) / len(v):.0f} | {max(v)}" for v in (counts[k][(rt, f)] for k in toks))
            out.append(f"| {rt} | {f} | {len(first)} | {cells} |")
    return [*out, ""]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    toks = {}
    for key in MODELS:
        spec = pinned(key)
        toks[key] = (tokenizer(spec), spec)
    parts = ["# Task A, FINAL SCREENING: rendered examples\n",
             "Generated by scripts/final_examples.py from tasks/failure_final.py (design \"final\"). Thinking off, each "
             "model's own chat template; the tools are rendered by the template in the system turn.\n"]  # fmt: skip
    for key, (tok, spec) in toks.items():
        parts.append(f"## {key}: one deploy base (seed {DEPLOY.seed}) at k = 6, every format\n")
        parts += rendered(tok, spec)
    parts += texts()
    parts += token_counts(toks)
    args.out.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
