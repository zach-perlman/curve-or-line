"""Explore kernels on the box (curveline.explore): one long-lived IPython kernel per NAME, cells sent over ssh by
scripts/box.sh kernel, every cell and output saved to runs/explore/<stamp>_NAME/notebook.ipynb. Run in the repo root:

    uv run python scripts/kernel.py start NAME [--local-only] [--question TEXT] [--foreground]
    uv run python scripts/kernel.py exec NAME [--file F] [--timeout SEC] [--prediction TEXT] [--show-output]
                                                                                    (stdin without --file)
    uv run python scripts/kernel.py card NAME --file F      (a checkpoint card: explore.CARD_TEMPLATE's fields)
    uv run python scripts/kernel.py rerun NAME [--timeout SEC]   (every code cell in a fresh kernel; the guard)
    uv run python scripts/kernel.py stop NAME | status [NAME] | list

start --foreground stays until the kernel exits (box.sh runs it in tmux session col-kernel-NAME); without it the
kernel is detached and start returns. exec exits 1 on an error in the cell, 3 on a timeout (the kernel is
interrupted, not killed); in a local-only kernel it prints no output unless --show-output (only for non-text output:
numbers, aggregates). rerun exits 1 when a cell does not reproduce (an original error reproduces when the replay
raises the same exception type); a missing kernel exits with a message.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from curveline import explore

ROOT = Path.cwd()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kernel.py", description="Explore kernels (curveline.explore).")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("start", help="start NAME's kernel and its run dir")
    p.add_argument("name")
    p.add_argument("--local-only", action="store_true", help="LOCAL_ONLY.txt: box.sh pull never copies the run dir")
    p.add_argument("--question", default="", help="the question this kernel explores (header cell, manifest)")
    p.add_argument("--foreground", action="store_true", help="stay until the kernel exits (tmux)")
    p = sub.add_parser("exec", help="run code in NAME's kernel and save the cell")
    p.add_argument("name")
    p.add_argument("--file", type=Path, help="code file (default: stdin)")
    p.add_argument("--timeout", type=float, default=600.0, help="seconds before the kernel is interrupted")
    p.add_argument("--prediction", help="one line, saved as a markdown cell before the code runs")
    p.add_argument("--show-output", action="store_true",
                   help="local-only kernels: print the cell's output (default: withheld); only for non-text output "
                        "(numbers, aggregates), never completions")  # fmt: skip
    p = sub.add_parser("card", help="append a checkpoint card")
    p.add_argument("name")
    p.add_argument("--file", type=Path, help="card markdown (default: stdin)")
    p = sub.add_parser("rerun", help="replay every code cell in a fresh kernel")
    p.add_argument("name")
    p.add_argument("--timeout", type=float, default=3600.0, help="per cell")
    p = sub.add_parser("stop", help="shut NAME's kernel down")
    p.add_argument("name")
    p = sub.add_parser("status", help="one kernel (or all)")
    p.add_argument("name", nargs="?")
    sub.add_parser("list", help="every kernel this tree has started")
    args = parser.parse_args(argv)

    if args.cmd == "start":
        st, proc = explore.start(ROOT, args.name, local_only=args.local_only, question=args.question,
                                 detach=not args.foreground)  # fmt: skip
        print(f">> kernel {args.name} pid {st['pid']}, run dir {st['run_dir']}" + (" (LOCAL ONLY)" * st["local_only"]))
        sys.stdout.flush()
        return proc.wait() if args.foreground else 0
    if args.cmd == "exec":
        code = args.file.read_text() if args.file else sys.stdin.read()
        if not code.strip():
            raise SystemExit("no code given (--file F or stdin)")
        text, status = explore.exec_code(ROOT, args.name, code, timeout=args.timeout, prediction=args.prediction,
                                         show_output=args.show_output)  # fmt: skip
        sys.stdout.write(text)
        return {"ok": 0, "error": 1, "timeout": 3}[status]
    if args.cmd == "card":
        path = explore.card(ROOT, args.name, args.file.read_text() if args.file else sys.stdin.read())
        print(f">> {path}")
        return 0
    if args.cmd == "rerun":
        live = explore.live_state(ROOT, args.name)
        if live is not None:
            print(f"!! kernel {args.name} is live: its model and the rerun's share the GPU", file=sys.stderr)
        rep = explore.rerun(ROOT, args.name, timeout=args.timeout)
        for c in rep["cells"]:
            print(f"   cell {c['cell']} [{c['execution_count']}] {c['verdict']} ({c['seconds']}s)")
        if rep["passed"]:
            print(f">> rerun passed: {len(rep['cells'])} code cells reproduced ({rep['run_dir']}/notebook.rerun.ipynb)")
            return 0
        f = rep["first_problem"]
        sys.stdout.flush()
        print(f"!! rerun failed at cell {f['cell']} [{f['execution_count']}]: {f['verdict']}", file=sys.stderr)
        if not explore.status(ROOT, args.name)["local_only"]:  # its outputs may hold completions: rerun.json only
            print(f"   was: {f['was']}\n   now: {f['now']}", file=sys.stderr)
        return 1
    if args.cmd == "stop":
        print(f">> {args.name}: {'stopped' if explore.stop(ROOT, args.name) else 'was not running'}")
        return 0
    if args.cmd == "status" and args.name:
        for k, v in explore.status(ROOT, args.name).items():
            print(f"{k}: {v}")
        return 0
    for name in explore.names(ROOT):  # list, or status without a name
        s = explore.status(ROOT, name)
        print(f"{name}: {'live' if s['live'] else 'stopped'}, {s['cells']} cells, {s['cards']} cards, {s['run_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
