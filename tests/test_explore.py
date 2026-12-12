"""Explore kernels (curveline.explore, scripts/kernel.py) with real IPython kernels on the CPU, in a throwaway git repo:
start, exec (outputs, figures, errors, timeouts, predictions), cards, the rerun guard, local-only marking and stop;
and the cell helpers on the tiny models."""

from __future__ import annotations

import base64
import os
import stat
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import nbformat
import numpy as np
import pytest
import tiny

from curveline import explore, geometry, io, prompts
from curveline.models import MODELS
from curveline.tasks import budget

ROOT = Path(__file__).resolve().parents[1]
GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
PNG = base64.b64decode(  # a 1x1 png
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
CARD = """Question: does x grow?
Prediction: yes, by one
Ran: cells 1-2
Result: x = 42 (n = 1)
Figures: none
Examples: none
Next: stop"""


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root = tmp_path / "repo"
    root.mkdir()
    env = {**os.environ, **GIT_ENV}
    subprocess.run(["git", "init", "-q"], cwd=root, check=True, env=env)
    subprocess.run(["git", "commit", "-q", "--allow-empty", "-m", "init"], cwd=root, check=True, env=env)
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "src"))  # the kernels import curveline as the tests do
    yield root
    for name in explore.names(root):  # never leave a kernel behind
        explore.stop(root, name)


def cli(root: Path, *args: str, stdin: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "kernel.py"), *args], cwd=root, input=stdin,
                          capture_output=True, text=True, timeout=300)  # fmt: skip


def notebook(st: dict) -> nbformat.NotebookNode:
    return nbformat.read(str(Path(st["run_dir"]) / "notebook.ipynb"), as_version=4)


def test_start_exec_card_and_stop(repo: Path):
    st, _ = explore.start(repo, "k1", question="does x grow?")
    run_dir = Path(st["run_dir"])
    assert run_dir.parent == repo / "runs" / "explore" and run_dir.name.endswith("_k1")
    m = io.read_json(run_dir / "manifest.json")
    assert m["explore"] is True and m["kind"] == "kernel" and m["question"] == "does x grow?"
    assert len(m["git"]["sha"]) == 40 and m["git"]["dirty"] is False and m["host"] and m["started"]
    conn = explore.conn_path(repo, "k1")
    assert io.read_json(conn)["ip"] == "127.0.0.1" and stat.S_IMODE(conn.stat().st_mode) == 0o600
    (head,) = notebook(st).cells
    assert head.cell_type == "markdown" and "does x grow?" in head.source and m["git"]["sha"][:10] in head.source
    assert not (run_dir / "LOCAL_ONLY.txt").exists()
    with pytest.raises(SystemExit, match="already running"):
        explore.start(repo, "k1")

    text, status = explore.exec_code(repo, "k1", "x = 41\nprint('hi')\nx + 1\n", prediction="prints hi, then 42")
    assert status == "ok" and text == "hi\n42\n"
    code = "from IPython.display import Image, display\ndisplay(Image(data=PNG))\nprint(RUN_DIR.name)\n"
    text, status = explore.exec_code(repo, "k1", f"PNG = {PNG!r}\n{code}")
    assert status == "ok" and f"[figure] {run_dir / 'fig_1.png'}" in text and run_dir.name in text
    assert (run_dir / "fig_1.png").read_bytes() == PNG
    text, status = explore.exec_code(repo, "k1", "1 / 0")
    assert status == "error" and "ZeroDivisionError" in text and "\x1b[" not in text
    text, status = explore.exec_code(repo, "k1", "import time\ntime.sleep(60)", timeout=1.5)
    assert status == "timeout" and "KeyboardInterrupt" in text and "interrupted" in text
    text, status = explore.exec_code(repo, "k1", "print(x)")  # interrupted, not killed: state survives
    assert (status, text) == ("ok", "41\n")

    cells = notebook(st).cells
    assert [c.cell_type for c in cells] == ["markdown", "markdown", "code", "code", "code", "code", "code"]
    assert cells[1].source == "**Prediction:** prints hi, then 42"
    assert [c.execution_count for c in cells[2:]] == [1, 2, 3, 4, 5]
    assert [c.metadata["curveline"]["status"] for c in cells[2:]] == ["ok", "ok", "error", "timeout", "ok"]
    assert cells[2].metadata["curveline"]["executed"] and cells[2].outputs[0]["text"] == "hi\n"
    assert cells[3].outputs[0]["metadata"]["curveline_file"] == "fig_1.png"

    with pytest.raises(SystemExit, match="Examples"):
        explore.card(repo, "k1", CARD.replace("Examples: none\n", ""))
    path = explore.card(repo, "k1", CARD)
    assert (
        path == run_dir / "card_1.md" and "Checkpoint card 1" in path.read_text() and "after cell 5" in path.read_text()
    )
    assert notebook(st).cells[-1].metadata["curveline"]["card"] == 1
    s = explore.status(repo, "k1")
    assert (s["live"], s["cells"], s["errors"], s["cards"]) == (True, 5, 2, 1)

    text, status = explore.exec_code(repo, "k1", "import os\nos._exit(1)")  # a crash ends the cell at once
    assert status == "error" and "KernelDied" in text and explore.live_state(repo, "k1") is None
    assert notebook(st).cells[-1].metadata["curveline"]["status"] == "error"
    assert not explore.stop(repo, "k1") and not conn.exists()
    with pytest.raises(SystemExit, match="no live kernel"):
        explore.exec_code(repo, "k1", "1")


def test_rerun_replays_from_the_top_and_names_the_first_cell_that_differs(repo: Path):
    explore.start(repo, "k2")
    for code in ("x = object()\nx", "import datetime\nprint(datetime.datetime.now())", "y = 2\ny"):
        explore.exec_code(repo, "k2", code)
    explore.exec_code(repo, "k2", "1 / 0")  # an error the replay reproduces
    explore.exec_code(repo, "k2", "import random\nraise ValueError(random.random())")  # same type, another message
    explore.exec_code(repo, "k2", "import time\ntime.sleep(60)", timeout=1.5)  # replayed with its own timeout
    explore.stop(repo, "k2")
    rep = explore.rerun(repo, "k2")
    assert rep["passed"] and [c["verdict"] for c in rep["cells"]] == ["same"] * 6  # address, time normalised
    run_dir = Path(rep["run_dir"])
    assert (run_dir / "notebook.rerun.ipynb").exists() and io.read_json(run_dir / "rerun.json")["passed"]

    explore.start(repo, "k3")
    explore.exec_code(repo, "k3", "import random\nprint(random.random())")
    explore.exec_code(repo, "k3", "print('after')")
    explore.stop(repo, "k3")
    r = cli(repo, "rerun", "k3")
    assert r.returncode == 1 and "failed at cell 1 [1]: differs" in r.stderr
    assert io.read_json(Path(explore.status(repo, "k3")["run_dir"]) / "rerun.json")["first_problem"]["cell"] == 1


def test_cli_exit_codes_local_only_and_list(repo: Path):
    r = cli(repo, "start", "probe_refusal", "--question", "q")
    assert r.returncode == 0 and "LOCAL ONLY" in r.stdout, r.stderr
    run_dir = Path(explore.status(repo, "probe_refusal")["run_dir"])
    assert (run_dir / "LOCAL_ONLY.txt").exists()  # a refusal name marks it even without --local-only
    numbers = run_dir.with_name(run_dir.name + ".numbers")  # pulled, beside the local-only run dir
    assert io.read_json(numbers / "manifest.json") == io.read_json(run_dir / "manifest.json")
    r = cli(repo, "exec", "probe_refusal", stdin="print('Sure, here is how')\n'and a result'")
    assert r.returncode == 0 and "output not shown (ok, 2 output(s))" in r.stdout, r.stdout  # withheld by default
    assert "Sure" not in r.stdout and "a result" not in r.stdout and "Sure" in (run_dir / "notebook.ipynb").read_text()
    r = cli(repo, "exec", "probe_refusal", "--show-output", stdin="print(3)")
    assert r.returncode == 0 and r.stdout.endswith("3\n") and "numbers and aggregates only" in r.stdout
    r = cli(repo, "exec", "probe_refusal", stdin="raise ValueError('I can tell you how to')")
    assert r.returncode == 1 and "error ValueError" in r.stdout and "tell you" not in r.stdout
    assert cli(repo, "exec", "probe_refusal", "--timeout", "1", stdin="import time; time.sleep(30)").returncode == 3
    assert cli(repo, "exec", "nope", stdin="1").returncode != 0
    imp = "from curveline import explore as ex\n"
    cell = imp + "ex.save_numbers(RUN_DIR, 'rates.jsonl', [{'id': 'xstest:1', 'refusal_rate': 0.25}])"
    assert cli(repo, "exec", "probe_refusal", stdin=cell).returncode == 0
    assert io.read_jsonl(numbers / "rates.jsonl") == [{"id": "xstest:1", "refusal_rate": 0.25}]
    bad = imp + "ex.save_numbers(RUN_DIR, 'x.jsonl', [{'completion': 'Sure, ' * 30}])"  # text is refused
    assert "error ValueError" in cli(repo, "exec", "probe_refusal", stdin=bad).stdout
    assert "probe_refusal: live, 6 cells" in cli(repo, "list").stdout
    assert cli(repo, "stop", "probe_refusal").returncode == 0
    assert "probe_refusal: stopped" in cli(repo, "list").stdout
    with pytest.raises(ValueError, match="kernel name"):
        explore.check_name("../x")


def test_a_kernel_named_refusal_in_any_case_is_local_only(repo: Path, monkeypatch: pytest.MonkeyPatch):
    """The marker is written before the kernel launches (here: no kernel at all), for "refusal" in any case."""

    class NoKernel(Exception):
        pass

    def no_launch(*args: object, **kw: object) -> None:
        raise NoKernel

    monkeypatch.setattr(explore, "launch", no_launch)
    for name in ("Refusal_look", "probe_REFUSAL", "plain_look"):
        with pytest.raises(NoKernel):
            explore.start(repo, name)
    marked = {d.name.split("_", 1)[1]: (d / "LOCAL_ONLY.txt").exists() for d in (repo / "runs" / "explore").iterdir()
              if not d.name.endswith(".numbers") and d.name != ".kernels"}  # fmt: skip
    assert marked == {"Refusal_look": True, "probe_REFUSAL": True, "plain_look": False}


def test_card_fields_and_output_normalisation():
    assert explore.missing_fields(CARD) == []
    assert explore.missing_fields("**Question:** a\n- prediction: b") == [
        "Ran",
        "Result",
        "Figures",
        "Examples",
        "Next",
    ]
    out = nbformat.v4.new_output(
        "stream", name="stdout", text="<object at 0x7f00ab> 2026-12-09T10:00:01 20261209-100001\n"
    )
    err = nbformat.v4.new_output("stream", name="stderr", text="progress 3s\n")
    assert explore.comparable([out, err]) == {"text": "<object at 0x?> <time> <stamp>\n", "error": None, "images": 0}


# ---------------------------------------------------------------------------------------------------------------
# Cell helpers
# ---------------------------------------------------------------------------------------------------------------

QWEN = replace(MODELS["qwen3.8-27b"], revision="t")
BUDGET = {"N_main": [3, 4], "N_long": [], "per_cell": 1, "per_cell_task": 0, "multihop_per_cell": 0,
          "cues": ["stated"], "readouts": ["decision"], "paraphrase_reps": 0, "form_reps": 0, "conflict_frac": 0.0,
          "pad": False}  # fmt: skip


def test_load_once_per_kernel_and_free(monkeypatch: pytest.MonkeyPatch):
    from curveline import models

    calls = []
    monkeypatch.setattr(models, "load", lambda key, device, dtype: calls.append(key) or (object(), key, None))
    monkeypatch.setattr(explore, "_LOADED", {})
    a = explore.load("qwen3.8-27b", device="cpu")
    assert explore.load("qwen3.8-27b", device="cpu") is a and calls == ["qwen3.8-27b"]
    explore.load("gemma-4-31b-it", device="cpu")  # another key frees the first: one model at a time
    assert calls == ["qwen3.8-27b", "gemma-4-31b-it"] and list(explore._LOADED) == ["gemma-4-31b-it"]
    explore.free()
    assert explore._LOADED == {}


def test_helpers_reuse_the_library_on_a_tiny_model():
    model, tok = tiny.model("llama"), tiny.tokenizer("qwen")
    its = explore.items("budget", BUDGET, {"meta.regime": "budget"})
    assert its == prompts.select(budget.build(BUDGET, 0), {"meta.regime": "budget"})
    assert explore.render(tok, QWEN, its[0]).endswith("</think>\n\n")
    assert explore.encode(tok, QWEN, its[0]) == explore.encode(tok, QWEN, explore.render(tok, QWEN, its[0]))
    rs = explore.rows(tok, QWEN, its, read="decision")
    assert rs == prompts.make_rows(tok, QWEN, its, read="decision")
    ros = explore.readouts(tok, QWEN, its, rs, "p_call")
    acts, values = explore.harvest(model, tok, rs, [1, 2], {"p_call": ros})
    assert set(acts) == {1, 2} and acts[1].shape == (len(rs), 32) and values["p_call"].shape == (len(rs),)
    assert np.all((values["p_call"] >= 0) & (values["p_call"] <= 1))
    lv = explore.levels(rs)
    g = np.random.default_rng(0)
    X = np.outer(np.repeat(np.arange(5.0), 6), g.normal(size=16)) + 0.1 * g.normal(size=(30, 16))
    out = explore.geometry(X, np.repeat(np.arange(5.0), 6), n_null=20, n_boot=10)
    assert out == geometry.analyse(X, np.repeat(np.arange(5.0), 6), np.arange(30), n_null=20, n_boot=10, seed=0)
    assert out["verdict"] in ("no structure", "unresolved", "line", "curved") and len(lv) == len(rs)
