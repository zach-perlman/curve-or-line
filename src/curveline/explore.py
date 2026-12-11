"""Explore kernels: one long-lived IPython kernel on the box with a model loaded, driven cell by cell from the VPS
(scripts/kernel.py, through scripts/box.sh kernel), every cell and its outputs saved to a notebook; plus thin helpers
for cells that reuse the library.

    python scripts/kernel.py start NAME [--local-only] [--question TEXT]
    python scripts/kernel.py exec NAME [--file F] [--timeout SEC] [--prediction TEXT] [--show-output]   (stdin: code)
    python scripts/kernel.py card NAME --file F | rerun NAME | stop NAME | status [NAME] | list

Files (runs/explore/ never makes the tree dirty, run.UNTRACKED_OUTPUTS):
    .kernels/NAME.json          the kernel's connection file (127.0.0.1 only; its HMAC key never leaves the box:
                                scripts/box.sh pull and restore skip .kernels/)
    .kernels/NAME.state.json    pid, run dir, start time, local_only; NAME.log the kernel's own output
    <YYYYmmdd-HHMMSS>_NAME/     the run dir, created with exist_ok=False:
        manifest.json           written first: explore true, git sha + dirty flag, host, GPU, packages, start time
        git_status.txt, git_diff.patch   when the tree is dirty (run.save_tree_state)
        notebook.ipynb          a header cell, then every prediction, code cell (outputs, execution count,
                                metadata.curveline: executed, seconds, status) and card, in order
        fig_<n>.png             each image/png output; card_<n>.md each checkpoint card
        LOCAL_ONLY.txt          --local-only (run.mark_local_only; also any NAME containing "refusal" in any
                                case): pull skips it
    <stamp>_NAME.numbers/       a local-only kernel's pullable numbers (run.numbers_dir): a copy of
                                manifest.json, and whatever cells save with save_numbers(RUN_DIR, name, rows)
        notebook.rerun.ipynb, rerun.json, rerun/    the last rerun (rerun/ is the fresh kernel's RUN_DIR)
Conventions
- Each kernel starts with RUN_DIR (a pathlib.Path) defined, where cells save their own files; the rerun kernel gets
  <run dir>/rerun instead, so a rerun never overwrites the original's files.
- A prediction is a markdown cell written before its code cell runs. A cell that errors or times out is still saved
  (a timeout interrupts the kernel, never kills it); exec then exits non-zero.
- rerun replays every code cell in a fresh kernel. A cell fails the guard when it errors where the original did not,
  or its stdout / result text differs after normalising memory addresses and timestamps. An original error counts as
  reproduced when the replay raises the same exception type (the message and traceback are not compared); a cell that
  timed out is replayed with its own timeout. stderr (progress bars, timings, warnings) is not compared; images by
  presence only.
- A local-only kernel's exec prints no output by default: only the cell's status, how many outputs it made, figure
  file names and an error's exception type; the outputs themselves stay in the notebook on the box. --show-output
  (exec_code(show_output=True)) prints them, for a cell whose output is non-text: numbers, shapes, aggregates, never
  completions.
- Explore kernels inform the design; they never gate anything and never back a claim (AGENTS.md). W&B is not used.
"""

from __future__ import annotations

import base64
import contextlib
import datetime as dt
import fcntl
import gc
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import nbformat
import numpy as np

from curveline import gpu, io, run

KERNELS = Path("runs") / "explore" / ".kernels"
NAME_RE = r"[A-Za-z0-9_.-]+"
READY_S = 120.0  # a fresh kernel must answer within this
GRACE_S = 60.0  # after a timeout's interrupt, how long to wait for the cell to stop
CARD_FIELDS = ("Question", "Prediction", "Ran", "Result", "Figures", "Examples", "Next")
CARD_TEMPLATE = """Question: <one line>
Prediction: <recorded before the cells ran>
Ran: <cells a-b, what they did>
Result: <numbers with n, the file / cell they come from>
Figures: <fig_<n>.png paths, or none>
Examples: <a few raw examples, fixed seed, stated as such>
Next: <the next question; go / redirect / stop is Zach's>"""
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
NORMALISE = (
    (re.compile(r"0x[0-9a-fA-F]+"), "0x?"),
    (re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?"), "<time>"),
    (re.compile(r"\b\d{8}-\d{6}\b"), "<stamp>"),
)


# ---------------------------------------------------------------------------------------------------------------
# Paths, state and liveness
# ---------------------------------------------------------------------------------------------------------------


def check_name(name: str) -> str:
    if not re.fullmatch(NAME_RE, name):
        raise ValueError(f"a kernel name is letters, digits, '_', '.', '-', got {name!r}")
    return name


def conn_path(root: Path, name: str) -> Path:
    return root / KERNELS / f"{check_name(name)}.json"


def state_path(root: Path, name: str) -> Path:
    return root / KERNELS / f"{check_name(name)}.state.json"


def log_path(root: Path, name: str) -> Path:
    return root / KERNELS / f"{check_name(name)}.log"


def read_state(root: Path, name: str) -> dict[str, Any] | None:
    path = state_path(root, name)
    return io.read_json(path) if path.exists() else None


def pid_alive(pid: int, marker: str | None = None) -> bool:
    """Whether pid runs (and, where /proc exists, its command line holds `marker`: a reused pid is not our kernel)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    cmdline = Path(f"/proc/{pid}/cmdline")
    if marker is None or not cmdline.exists():
        return True
    with contextlib.suppress(OSError):
        if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
            return False  # a zombie: exited, not yet reaped
    return marker in cmdline.read_bytes().decode(errors="replace")


def live_state(root: Path, name: str) -> dict[str, Any] | None:
    """NAME's state if its kernel runs, else None."""
    st = read_state(root, name)
    return st if st is not None and pid_alive(st["pid"], str(conn_path(root, name))) else None


def need_live(root: Path, name: str) -> dict[str, Any]:
    st = live_state(root, name)
    if st is None:
        raise SystemExit(f"no live kernel {name}: python scripts/kernel.py start {name}")
    return st


def names(root: Path) -> list[str]:
    return sorted(p.name.removesuffix(".state.json") for p in (root / KERNELS).glob("*.state.json"))


@contextlib.contextmanager
def locked(root: Path, name: str) -> Iterator[None]:
    """One writer per kernel at a time (exec, card, start): a second waits."""
    path = root / KERNELS / f"{check_name(name)}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


# ---------------------------------------------------------------------------------------------------------------
# The kernel process and one cell
# ---------------------------------------------------------------------------------------------------------------


def launch(conn: Path, cwd: Path, log: Path, *, detach: bool = True) -> subprocess.Popen:
    """A fresh IPython kernel (this interpreter, so the repo venv) bound to 127.0.0.1, connection file `conn` (0600),
    output appended to `log`; detach=True puts it in its own session, so it outlives the caller and an ssh drop."""
    from jupyter_client.connect import write_connection_file

    conn.parent.mkdir(parents=True, exist_ok=True)
    conn.unlink(missing_ok=True)
    write_connection_file(str(conn), ip="127.0.0.1")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as out:
        return subprocess.Popen(
            [sys.executable, "-m", "ipykernel_launcher", "-f", str(conn)],
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=detach,
            env=gpu.alloc_env({**os.environ, "PYTHONUNBUFFERED": "1"}),
        )


def connect(conn: Path, timeout: float = READY_S) -> Any:
    """A blocking client on a running kernel, ready (raises RuntimeError if it does not answer in time)."""
    from jupyter_client.blocking.client import BlockingKernelClient

    kc = BlockingKernelClient(connection_file=str(conn))
    kc.load_connection_file()
    kc.start_channels()
    kc.wait_for_ready(timeout=timeout)
    return kc


def _merge_streams(outputs: list[Any]) -> list[Any]:
    out: list[Any] = []
    for o in outputs:
        if out and o.output_type == "stream" and out[-1].output_type == "stream" and out[-1].name == o.name:
            out[-1].text += o.text
        else:
            out.append(o)
    return out


def run_cell(
    kc: Any, code: str, *, timeout: float, interrupt: Callable[[], None], alive: Callable[[], bool] | None = None
) -> dict[str, Any]:
    """Execute `code` and collect its outputs (nbformat outputs, streams merged). Past `timeout` seconds the kernel is
    interrupted and the cell's outputs so far kept; a kernel that dies (alive() false: a crash, the OOM killer) ends
    the cell at once as an error. Returns outputs, execution_count, status (ok | error | timeout) and seconds."""
    from nbformat.v4 import new_output, output_from_msg

    t0 = time.time()
    msg_id = kc.execute(code, store_history=True, allow_stdin=False)
    deadline, status, outputs = t0 + timeout, "ok", []
    count = None
    while True:
        left = deadline - time.time()
        if left <= 0:
            if status == "timeout":  # the interrupt did not stop it either
                break
            status, deadline = "timeout", time.time() + GRACE_S
            interrupt()
            continue
        try:
            msg = kc.get_iopub_msg(timeout=min(left, 1.0))
        except Exception:  # queue.Empty
            if alive is not None and not alive():
                outputs.append(new_output("error", ename="KernelDied", evalue="the kernel process exited",
                                          traceback=["KernelDied: the kernel process exited during this cell"]))  # fmt: skip
                status = "error"
                break
            continue
        if msg["parent_header"].get("msg_id") != msg_id:
            continue
        kind, content = msg["msg_type"], msg["content"]
        if kind == "status" and content["execution_state"] == "idle":
            break
        if kind == "execute_input":
            count = content.get("execution_count")
        elif kind == "clear_output":
            outputs = []
        elif kind in ("stream", "display_data", "execute_result", "error"):
            outputs.append(output_from_msg(msg))
            if kind == "error" and status == "ok":
                status = "error"
    with contextlib.suppress(Exception):
        reply = kc.get_shell_msg(timeout=5)
        count = reply["content"].get("execution_count", count)
        if reply["content"].get("status") == "error" and status == "ok":
            status = "error"
    return {"outputs": _merge_streams(outputs), "execution_count": count, "status": status,
            "seconds": round(time.time() - t0, 2)}  # fmt: skip


def save_figures(outputs: Sequence[Any], run_dir: Path) -> list[Path]:
    """Each image/png output as the next fig_<n>.png in run_dir (its name also in the output's metadata)."""
    taken = [int(m.group(1)) for p in run_dir.glob("fig_*.png") if (m := re.fullmatch(r"fig_(\d+)\.png", p.name))]
    n, paths = max(taken, default=0), []
    for o in outputs:
        png = o.get("data", {}).get("image/png") if o.output_type in ("display_data", "execute_result") else None
        if png:
            n += 1
            path = io.atomic_write_bytes(run_dir / f"fig_{n}.png", base64.b64decode(png))
            o.setdefault("metadata", {})["curveline_file"] = path.name
            paths.append(path)
    return paths


def outputs_text(outputs: Sequence[Any], run_dir: Path | None = None) -> str:
    """Outputs as plain text: streams, results' text/plain (or what else they hold), figure paths, tracebacks."""
    parts: list[str] = []
    for o in outputs:
        if o.output_type == "stream":
            parts.append(o.text if o.name == "stdout" else "".join(f"[stderr] {s}\n" for s in o.text.splitlines()))
        elif o.output_type == "error":
            parts.append(ANSI.sub("", "\n".join(o.traceback)) + "\n")
        else:
            data, name = o.get("data", {}), o.get("metadata", {}).get("curveline_file")
            if name:
                parts.append(f"[figure] {(run_dir / name) if run_dir else name}\n")
            elif "text/plain" in data:
                parts.append(data["text/plain"] + "\n")
            else:
                parts.append(f"[{', '.join(sorted(data))} output: in the notebook]\n")
    return "".join(parts)


def comparable(outputs: Sequence[Any]) -> dict[str, Any]:
    """What rerun compares: stdout and result text (normalised), error type, image count."""
    text = []
    for o in outputs:
        if o.output_type == "stream" and o.name == "stdout":
            text.append(o.text)
        elif o.output_type in ("execute_result", "display_data") and "text/plain" in o.get("data", {}):
            text.append(o["data"]["text/plain"] + "\n")
    joined = ANSI.sub("", "".join(text))
    for pattern, repl in NORMALISE:
        joined = pattern.sub(repl, joined)
    errors = [o.ename for o in outputs if o.output_type == "error"]
    images = sum(1 for o in outputs if "image/png" in o.get("data", {}))
    return {"text": joined, "error": errors[0] if errors else None, "images": images}


# ---------------------------------------------------------------------------------------------------------------
# The notebook
# ---------------------------------------------------------------------------------------------------------------


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def read_nb(path: Path) -> Any:
    return nbformat.read(str(path), as_version=4)


def write_nb(path: Path, nb: Any) -> Path:
    return io.atomic_write_text(path, nbformat.writes(nb))


def append_cells(path: Path, cells: Sequence[Any]) -> None:
    nb = read_nb(path)
    nb.cells.extend(cells)
    write_nb(path, nb)


def markdown(text: str, **meta: Any) -> Any:
    return nbformat.v4.new_markdown_cell(text, metadata={"curveline": {"recorded": now(), **meta}})


def setup_code(run_dir: Path) -> str:
    return f"from pathlib import Path as _P\nRUN_DIR = _P({str(run_dir)!r})\ndel _P\n"


# ---------------------------------------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------------------------------------


def manifest(root: Path, name: str, run_dir: Path, *, question: str, local_only: bool) -> dict[str, Any]:
    state = run.git_state(root)
    if state["dirty"]:
        run.save_tree_state(root, run_dir, state)
    card = gpu.query()
    return {
        "id": name,
        "kind": "kernel",
        "explore": True,
        "question": question,
        "local_only": local_only,
        "git": {k: v for k, v in state.items() if k != "status"},
        "host": platform.node(),
        "gpu": card.name if card is not None else None,
        "packages": run.package_versions(),
        "python": sys.version.split()[0],
        "argv": sys.argv,
        "started": now(),
    }


def header(name: str, m: dict[str, Any], run_dir: Path) -> str:
    git = f"{m['git']['sha'][:10]}{' (dirty: git_diff.patch)' if m['git']['dirty'] else ''}"
    lines = [
        f"# Explore kernel {name}",
        "",
        f"Question: {m['question'] or '(none given)'}",
        "",
        f"- started {m['started']} on {m['host']}, GPU {m['gpu'] or 'none'}, git {git}, python {m['python']}",
        f"- run dir `{run_dir}`; cells see it as `RUN_DIR`",
        "- explore: true. Explore runs inform the design; they never gate anything and never back a claim.",
    ]
    if m["local_only"]:
        lines.append(f"- {run.LOCAL_ONLY_NOTE}")
    return "\n".join(lines)


def start(root: Path, name: str, *, local_only: bool = False, question: str = "", detach: bool = True) -> Any:
    """Start NAME's kernel and its run dir (refused while NAME has a live kernel); returns (state, Popen)."""
    with locked(root, name):
        if live_state(root, name) is not None:
            raise SystemExit(f"kernel {name} is already running: python scripts/kernel.py status {name}")
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = root / "runs" / "explore" / f"{stamp}_{name}"
        run_dir.mkdir(parents=True, exist_ok=False)
        local_only = run.mark_local_only(run_dir, "refusal" if "refusal" in name.lower() else "", force=local_only)
        m = manifest(root, name, run_dir, question=question, local_only=local_only)
        io.write_json(run_dir / "manifest.json", m)
        if local_only:  # the run dir stays on the box: its numbers dir (pulled) starts with the manifest
            run.export_numbers(run_dir, ("manifest.json",))
        nb = nbformat.v4.new_notebook()
        nb.metadata["curveline"] = {"name": name, "run_dir": str(run_dir), "git": m["git"]}
        nb.cells.append(markdown(header(name, m, run_dir), header=True))
        write_nb(run_dir / "notebook.ipynb", nb)
        conn = conn_path(root, name)
        proc = launch(conn, root, log_path(root, name), detach=detach)
        st = {"name": name, "pid": proc.pid, "run_dir": str(run_dir), "started": m["started"],
              "local_only": local_only, "question": question}  # fmt: skip
        io.write_json(state_path(root, name), st)
        try:
            kc = connect(conn)
            try:
                kc.execute_interactive(setup_code(run_dir), silent=True, store_history=False, timeout=READY_S)
            finally:
                kc.stop_channels()
        except BaseException:
            stop_pid(proc.pid)
            raise
        return st, proc


def exec_code(
    root: Path,
    name: str,
    code: str,
    *,
    timeout: float = 600.0,
    prediction: str | None = None,
    show_output: bool = False,
) -> tuple[str, str]:
    """Run `code` in NAME's kernel; save the prediction (first) and the cell to the notebook. Returns (text, status):
    the outputs as text, except in a local-only kernel without show_output, where only withheld(...) is returned."""
    st = need_live(root, name)
    run_dir = Path(st["run_dir"])
    nb_path = run_dir / "notebook.ipynb"
    with locked(root, name):
        if prediction:
            append_cells(nb_path, [markdown(f"**Prediction:** {prediction.strip()}", prediction=True)])
        kc = connect(conn_path(root, name), timeout=30)
        try:
            started = now()
            res = run_cell(kc, code, timeout=timeout, interrupt=lambda: os.kill(st["pid"], signal.SIGINT),
                           alive=lambda: pid_alive(st["pid"], str(conn_path(root, name))))  # fmt: skip
        finally:
            kc.stop_channels()
        save_figures(res["outputs"], run_dir)
        cell = nbformat.v4.new_code_cell(code.rstrip("\n"), execution_count=res["execution_count"])
        cell.outputs = res["outputs"]
        cell.metadata["curveline"] = {"executed": started, "seconds": res["seconds"], "status": res["status"],
                                      "timeout": timeout}  # fmt: skip
        append_cells(nb_path, [cell])
    if not st["local_only"]:
        text = outputs_text(res["outputs"], run_dir)
    elif show_output:
        text = f"[LOCAL ONLY kernel {name}, --show-output: numbers and aggregates only, never completions]\n"
        text += outputs_text(res["outputs"], run_dir)
    else:
        text = withheld(name, res["outputs"], res["status"])
    if res["status"] == "timeout":
        text += f"!! timeout after {timeout:g}s: kernel interrupted (still running, state kept)\n"
    return text, res["status"]


def withheld(name: str, outputs: Sequence[Any], status: str) -> str:
    """What a local-only kernel's exec prints instead of the outputs: their number, figure file names and an error's
    exception type (never its message or traceback, which can quote a completion)."""
    figures = [o["metadata"]["curveline_file"] for o in outputs if o.get("metadata", {}).get("curveline_file")]
    errors = [o.ename for o in outputs if o.output_type == "error"]
    parts = [f"{status}, {len(outputs)} output(s)"]
    if figures:
        parts.append(f"figure {', '.join(figures)}")
    if errors:
        parts.append(f"error {errors[0]}")
    return (
        f"[LOCAL ONLY kernel {name}: output not shown ({'; '.join(parts)}); it is in the notebook on the box. "
        "--show-output prints a cell's output when it is non-text (numbers, aggregates), never completions]\n"
    )


def missing_fields(text: str) -> list[str]:
    return [f for f in CARD_FIELDS if not re.search(rf"^[\s>*#_-]*{f}\b", text, re.IGNORECASE | re.MULTILINE)]


def card(root: Path, name: str, text: str) -> Path:
    """Write the next card_<n>.md and append it to the notebook; refused if a field of CARD_FIELDS is missing."""
    st = read_state(root, name)
    if st is None:
        raise SystemExit(f"no kernel {name}")
    if missing := missing_fields(text):
        raise SystemExit(f"the card lacks {missing}; one line each:\n{CARD_TEMPLATE}")
    run_dir = Path(st["run_dir"])
    with locked(root, name):
        nb = read_nb(run_dir / "notebook.ipynb")
        n = 1 + sum(1 for c in nb.cells if "card" in c.metadata.get("curveline", {}))
        counts = [c.execution_count for c in nb.cells if c.cell_type == "code" and c.execution_count]
        head = f"## Checkpoint card {n} ({now()}, after cell {max(counts, default=0)})"
        body = f"{head}\n\n{text.strip()}\n"
        path = io.atomic_write_text(run_dir / f"card_{n}.md", body)
        nb.cells.append(markdown(body, card=n))
        write_nb(run_dir / "notebook.ipynb", nb)
    return path


def rerun(root: Path, name: str, *, timeout: float = 3600.0) -> dict[str, Any]:
    """Replay every code cell of NAME's notebook in a fresh kernel into notebook.rerun.ipynb; rerun.json says which
    cells reproduced (module docstring) and which was the first that did not."""
    st = read_state(root, name)
    if st is None:
        raise SystemExit(f"no kernel {name}")
    run_dir = Path(st["run_dir"])
    nb = read_nb(run_dir / "notebook.ipynb")
    out_dir = run_dir / "rerun"
    out_dir.mkdir(exist_ok=True)
    conn = run_dir / ".rerun.json"
    proc = launch(conn, root, run_dir / "rerun.log")
    cells: list[dict[str, Any]] = []
    first = None
    try:
        kc = connect(conn)
        try:
            kc.execute_interactive(setup_code(out_dir), silent=True, store_history=False, timeout=READY_S)
            for i, c in enumerate(nb.cells):
                if c.cell_type != "code":
                    continue
                meta = c.metadata.get("curveline", {})
                timed_out = meta.get("status") == "timeout"  # replayed with its own timeout: interrupted again
                limit = float(meta.get("timeout", timeout)) if timed_out else timeout
                res = run_cell(kc, c.source, timeout=limit, interrupt=lambda: proc.send_signal(signal.SIGINT),
                               alive=lambda: proc.poll() is None)  # fmt: skip
                was, now_ = comparable(c.outputs), comparable(res["outputs"])
                if res["status"] == "timeout" and not timed_out:
                    verdict = "timeout"
                elif now_["error"] != was["error"]:
                    verdict = "error" if now_["error"] else "error_gone"
                elif now_["text"] != was["text"]:
                    verdict = "differs"
                elif now_["images"] != was["images"]:
                    verdict = "images_differ"
                else:
                    verdict = "same"
                rec = {"cell": i, "execution_count": c.execution_count, "verdict": verdict, "seconds": res["seconds"]}
                if verdict != "same":
                    rec["was"], rec["now"] = was, now_
                    first = first if first is not None else rec
                cells.append(rec)
                c.outputs, c.execution_count = res["outputs"], res["execution_count"]
                c.metadata.setdefault("curveline", {})["rerun"] = {"verdict": verdict, "seconds": res["seconds"]}
                save_figures(c.outputs, out_dir)
                if verdict == "timeout":
                    break
        finally:
            kc.stop_channels()
    finally:
        stop_pid(proc.pid)
        conn.unlink(missing_ok=True)
    write_nb(run_dir / "notebook.rerun.ipynb", nb)
    report = {"name": name, "run_dir": str(run_dir), "finished": now(), "cells": cells, "first_problem": first,
              "passed": first is None}  # fmt: skip
    io.write_json(run_dir / "rerun.json", report)
    return report


def stop_pid(pid: int, wait_s: float = 10.0) -> None:
    """SIGTERM, then SIGKILL after wait_s; reaps it if it is our child."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            return
        t0 = time.time()
        while time.time() - t0 < wait_s:
            with contextlib.suppress(ChildProcessError):
                if os.waitpid(pid, os.WNOHANG)[0] == pid:
                    return
            if not pid_alive(pid):
                return
            time.sleep(0.1)


def stop(root: Path, name: str) -> bool:
    """Shut NAME's kernel down (a clean shutdown request, then signals); returns whether one was running. The
    connection file goes; the state file stays (status shows the last run dir)."""
    st = live_state(root, name)
    if st is not None:
        with contextlib.suppress(Exception):
            kc = connect(conn_path(root, name), timeout=10)
            kc.shutdown()
            kc.stop_channels()
            t0 = time.time()
            while pid_alive(st["pid"], str(conn_path(root, name))) and time.time() - t0 < 10:
                time.sleep(0.1)
        stop_pid(st["pid"])
    conn_path(root, name).unlink(missing_ok=True)
    return st is not None


def gpu_used_gb(pid: int) -> float | None:
    """GiB nvidia-smi lists for pid (None without nvidia-smi or when it lists none: containers often hide pids)."""
    if shutil.which("nvidia-smi") is None:
        return None
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=False).stdout  # fmt: skip
    used = [float(m) for p, m in (line.split(",") for line in out.strip().splitlines() if "," in line)
            if p.strip() == str(pid)]  # fmt: skip
    return round(sum(used) / 1024, 2) if used else None


def status(root: Path, name: str) -> dict[str, Any]:
    st = read_state(root, name)
    if st is None:
        raise SystemExit(f"no kernel {name}")
    run_dir = Path(st["run_dir"])
    nb = read_nb(run_dir / "notebook.ipynb") if (run_dir / "notebook.ipynb").exists() else None
    cells = [c for c in (nb.cells if nb else []) if c.cell_type == "code"]
    live = live_state(root, name) is not None
    card_ = gpu.query()
    return {
        "name": name,
        "live": live,
        "pid": st["pid"],
        "run_dir": str(run_dir),
        "started": st["started"],
        "local_only": st["local_only"],
        "cells": len(cells),
        "errors": sum(1 for c in cells if c.metadata.get("curveline", {}).get("status") != "ok"),
        "cards": len(list(run_dir.glob("card_*.md"))),
        "gpu_kernel_gb": gpu_used_gb(st["pid"]) if live else None,
        "gpu_card": f"{card_.used_gb:.1f} / {card_.total_gb:.1f} GiB used ({card_.name})" if card_ else None,
    }


# ---------------------------------------------------------------------------------------------------------------
# Helpers for cells: the library's own functions, with the model loaded once per kernel
# ---------------------------------------------------------------------------------------------------------------

_LOADED: dict[str, tuple[Any, Any, Any]] = {}


def load(key: str, device: str = "cuda", dtype: str | None = None) -> tuple[Any, Any, Any]:
    """(model, tokenizer, pinned spec) through models.load, once per kernel: a second call returns the same objects;
    loading another key frees the first (one large model on the GPU at a time)."""
    from curveline import models

    if key not in _LOADED:
        free()
        _LOADED[key] = models.load(key, device=device, dtype=dtype)
    return _LOADED[key]


def free() -> None:
    """Drop the loaded model and give its GPU memory back (before a lanes plan or a rerun shares the card)."""
    _LOADED.clear()
    gc.collect()
    import torch

    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def items(task: str, params: dict[str, Any] | None = None, where: dict[str, Any] | None = None, seed: int = 0) -> list:
    """A task's items (pipeline.TASKS[task].build(params, seed)), filtered as prompts.select(where)."""
    from curveline import pipeline

    return pipeline.task_items(task, params or {}, where, seed)


def render(tok: Any, spec: Any, item: Any) -> str:
    """The prompt text as the model reads it (chat.render: thinking off, empty thought, prefill)."""
    from curveline import chat

    return chat.render(tok, spec, item)


def encode(tok: Any, spec: Any, item: Any) -> list[int]:
    """Token ids of an item's prompt (or of a string), exactly one BOS where the model wants one (chat.encode)."""
    from curveline import chat

    return chat.encode(tok, spec, item if isinstance(item, str) else chat.render(tok, spec, item))


def rows(tok: Any, spec: Any, its: Sequence[Any], **kw: Any) -> list:
    """prompts.make_rows(tok, spec, items, **kw): read, level_key, level_bin, level_range, max_reads, seed."""
    from curveline import prompts

    return prompts.make_rows(tok, spec, its, **kw)


def readouts(tok: Any, spec: Any, its: Sequence[Any], rs: Sequence[Any], which: str) -> list:
    """The readout `which` of each row (prompts.readouts_of; equal readouts shared)."""
    from curveline import prompts

    return prompts.readouts_of(tok, spec, {it.id: it for it in its}, rs, which)


def harvest(
    model: Any, tok: Any, rs: Sequence[Any], layers: Sequence[int], ros: dict[str, list] | None = None, bs: int = 8
) -> tuple[dict[int, np.ndarray], dict[str, np.ndarray]]:
    """passes.harvest: fp32 block outputs at each row's read position ({layer: [n, d]}) and the unsteered readout
    values per name ({name: [n]}; ros = {name: one Readout per row})."""
    from curveline import passes

    return passes.harvest(model, tok, rs, layers, ros or {}, bs=bs)


def save_numbers(run_dir: Path, name: str, rows: Sequence[dict[str, Any]]) -> Path:
    """A local-only kernel's per-row numbers (ids, labels, scores, readouts; never text: run.no_text refuses strings
    over run.LABEL_MAX characters) as <run dir>.numbers/<name> (.jsonl), which box.sh pull copies. Call it with
    RUN_DIR; in a rerun they land inside the original run dir (RUN_DIR is <run dir>/rerun), which stays on the box."""
    return run.write_numbers(Path(run_dir), name, rows)


def levels(rs: Sequence[Any]) -> np.ndarray:
    from curveline import prompts

    return prompts.levels_of(rs)


def geometry(
    acts: Any, lv: Any, clusters: Any = None, *, n_null: int = 200, n_boot: int = 200, seed: int = 0, **kw: Any
) -> dict[str, Any]:
    """geometry.analyse on a small set (clusters default: one per row), with fewer null and bootstrap draws than a
    report uses (>= 1000): a quick look, never a gate."""
    from curveline import geometry as g

    cl = np.arange(len(np.asarray(lv))) if clusters is None else clusters
    return g.analyse(acts, lv, cl, n_null=n_null, n_boot=n_boot, seed=seed, **kw)
