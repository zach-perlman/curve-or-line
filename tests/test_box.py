"""scripts/box.sh against a fake box: ssh, scp and the box's run_job.sh replaced by local stand-ins, so setup, sync,
lanes, status, pull and restore run end to end on the CPU (the "box" is a directory)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FAKE_SSH = """#!/usr/bin/env bash
# drop the options and the host, run the remote command here
while [[ "$1" == -* ]]; do case "$1" in -o|-p|-l|-i|-e) shift 2 ;; *) shift ;; esac; done
shift
exec bash -c "$*"
"""
FAKE_SCP = """#!/usr/bin/env bash
while [[ "$1" == -* ]]; do shift; done
exec cp "$1" "${2#*:}"
"""
FAKE_RUN_JOB = """#!/usr/bin/env bash
printf '%s\\n' "$@" > "$(dirname "$0")/started_$1"
"""
FAKE_UV = f"""#!/usr/bin/env bash
# uv run python ARGS -> this interpreter (the shared venv) with ARGS
shift 2
exec {sys.executable} "$@"
"""
GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}


def put(path: Path, text: str = "x\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


@pytest.fixture
def world(tmp_path: Path) -> Iterator[dict]:
    if not shutil.which("rsync"):
        pytest.skip("no rsync")
    bin_ = tmp_path / "bin"
    for name, text in (("ssh", FAKE_SSH), ("scp", FAKE_SCP), ("run_job.sh", FAKE_RUN_JOB), ("uv", FAKE_UV)):
        put(bin_ / name, text).chmod(0o755)
    vps = tmp_path / "vps"
    put(vps / "scripts" / "box.sh", (ROOT / "scripts" / "box.sh").read_text())
    put(vps / "configs" / "plans" / "day1.yaml", "jobs: []\n")
    put(vps / ".gitignore", "results/\nruns/\nlog/\ncache/\n.env\n")
    env = {**os.environ, **GIT_ENV, "PATH": f"{bin_}:{os.environ['PATH']}", "HOME": str(tmp_path / "home"),
           "BOX_DIR": str(tmp_path / "box" / "curve-or-line"), "BOX_RUN_JOB": str(bin_ / "run_job.sh"),
           "BOX_RUNS": str(tmp_path / "runs"), "TMUX_TMPDIR": str(tmp_path / "tmux"),
           "PYTHONPATH": str(ROOT / "src")}  # fmt: skip
    env.pop("TMUX", None)  # a tmux server of the test's own (TMUX_TMPDIR), never the caller's
    (tmp_path / "tmux").mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=vps, check=True, env=env)
    subprocess.run(["git", "add", "."], cwd=vps, check=True, env=env)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=vps, check=True, env=env)
    put(
        tmp_path / "home" / ".env",
        "HF_TOKEN=hf_secret_value\nWANDB_API_KEY=wandb_secret_value\nGITHUB_TOKEN=gh_secret\n",
    )
    (tmp_path / "box").mkdir()
    yield {"tmp": tmp_path, "vps": vps, "box": tmp_path / "box" / "curve-or-line", "bin": bin_, "env": env}
    if shutil.which("tmux"):
        subprocess.run(["tmux", "kill-server"], env=env, capture_output=True, check=False)


def commit(w: dict, msg: str) -> None:
    subprocess.run(["git", "add", "."], cwd=w["vps"], check=True, env=w["env"])
    subprocess.run(["git", "commit", "-qm", msg], cwd=w["vps"], check=True, env=w["env"])


def box(w: dict, *args: str, ok: bool = True) -> subprocess.CompletedProcess[str]:
    r = subprocess.run(["bash", str(w["vps"] / "scripts" / "box.sh"), *args], env=w["env"], capture_output=True,
                       text=True)  # fmt: skip
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    assert "secret" not in r.stdout + r.stderr  # no secret value is ever printed
    return r


def test_setup_ships_a_bundle_and_only_two_secrets(world):
    r = box(world, "setup", "session1")
    assert "bundle" in r.stdout and (world["box"] / ".git").is_dir()
    env_lines = (world["box"] / ".env").read_text().split()
    assert sorted(env_lines) == ["HF_TOKEN=hf_secret_value", "WANDB_API_KEY=wandb_secret_value"]
    assert oct((world["box"] / ".env").stat().st_mode & 0o777) == "0o600"
    (started,) = world["bin"].glob("started_col-setup-*")
    _, where, cmd = started.read_text().splitlines()
    assert where == str(world["box"]) and cmd == "SESSION=session1 bash infra/setup_box.sh"
    put(world["box"] / ".env", "HF_HOME=/workspace/hf\nHF_TOKEN=old\n")
    box(world, "setup")  # a re-run keeps setup_box's lines and refreshes the two secrets
    assert sorted((world["box"] / ".env").read_text().split()) == [
        "HF_HOME=/workspace/hf", "HF_TOKEN=hf_secret_value", "WANDB_API_KEY=wandb_secret_value"]  # fmt: skip


def test_sync_fast_forwards_and_refuses_a_dirty_box(world):
    box(world, "setup")
    put(world["vps"] / "configs" / "plans" / "week1.yaml", "jobs: []\n")
    subprocess.run(["git", "add", "."], cwd=world["vps"], check=True, env=world["env"])
    subprocess.run(["git", "commit", "-qm", "week1"], cwd=world["vps"], check=True, env=world["env"])
    box(world, "sync")
    assert (world["box"] / "configs" / "plans" / "week1.yaml").exists()
    put(world["box"] / "configs" / "plans" / "day1.yaml", "edited on the box\n")
    assert "dirty" in box(world, "sync", ok=False).stderr


def test_lanes_runs_the_plan_in_the_foreground_of_run_job_at_the_same_commit(world):
    box(world, "setup")
    box(world, "lanes", "configs/plans/day1.yaml", "--", "--skip-done")
    (started,) = world["bin"].glob("started_col-lanes-day1-*")
    _, where, cmd = started.read_text().splitlines()
    assert where == str(world["box"]) and cmd.endswith(
        "exec uv run python -m curveline.lanes configs/plans/day1.yaml --skip-done"
    )
    assert ". ./.env" in cmd and "tmux" not in cmd and "make" not in cmd  # its own foreground, not run.sh's tmux
    put(world["vps"] / "x.txt")
    subprocess.run(["git", "add", "."], cwd=world["vps"], check=True, env=world["env"])
    subprocess.run(["git", "commit", "-qm", "x"], cwd=world["vps"], check=True, env=world["env"])
    assert "box.sh sync" in box(world, "lanes", "configs/plans/day1.yaml", ok=False).stderr
    assert "no plan" in box(world, "lanes", "configs/plans/nope.yaml", ok=False).stderr


def test_status_reports_the_exit_line(world):
    put(world["tmp"] / "runs" / "col-lanes-day1-1206-0400.log", "START\nplan ok\nEXIT 0 2026-12-06T04:00:00\n")
    r = box(world, "status", "col-lanes-day1-1206-0400")
    assert "plan ok" in r.stdout and "finished (EXIT 0" in r.stdout


def test_pull_never_copies_local_only_dirs_or_refusal_completions_and_restore_puts_back(world):
    b = world["box"]
    keep = [
        "results/exp03_budget_gate/20261206-010000_budget_qwen36/summary.json",
        "results/exp08_refusal_gate/20261206-020000_measure_qwen36/summary.json",
        "results/exp08_refusal_gate/20261206-020000_measure_qwen36/gate_note.md",
        "runs/explore/exp10_harvest/20261206-030000_e2_harvest/acts_meta.json",
        "log/lanes-day1-20261206-010000.log",
        "cache/check_cache_qwen3.6-27b.json",
    ]
    local = [
        "results/exp02_examples/20261206-040000_examples_qwen36/examples.html",  # LOCAL_ONLY.txt beside it
        "results/exp02_examples/20261206-040000_examples_qwen36/LOCAL_ONLY.txt",
        "results/exp08_refusal_gate/20261206-020000_measure_qwen36/completions.jsonl",
        "results/exp08_refusal_gate/20261206-020000_measure_qwen36/main_samples.jsonl",
        "results/exp08_refusal_gate/20261206-020000_measure_qwen36/guard_requests.jsonl",
        "results/exp08_refusal_gate/20261206-020000_measure_qwen36/handlabel.csv",
        "results/exp12_steer/20261206-050000_refusal_qwen36_pick/steer_samples.jsonl",
    ]
    other = ["log/lanes.lock", "cache/smoke/exp00/x.json", ".env", "data/raw/xstest_prompts.csv"]
    for rel in keep + local + other:
        put(b / rel)
    box(world, "pull")
    vps = world["vps"]
    assert all((vps / rel).exists() for rel in keep)
    assert not [rel for rel in local + other if (vps / rel).exists()]
    assert not (vps / "results" / "exp02_examples").exists()
    fresh = world["tmp"] / "fresh" / "curve-or-line"
    (fresh / ".git").mkdir(parents=True)
    box({**world, "env": {**world["env"], "BOX_DIR": str(fresh)}}, "restore")
    assert all((fresh / rel).exists() for rel in keep) and not (fresh / "log" / "lanes.lock").exists()


def test_a_run_dir_marked_by_mark_local_only_is_never_pulled(world):
    """The marker run.mark_local_only writes for a refusal run keeps the whole dir on the box, whatever it is named."""
    from curveline.run import mark_local_only

    run_dir = world["box"] / "results" / "exp12_steer" / "20261206-060000_steer_pick"
    for name in ("sampled.json", "summary.json"):
        put(run_dir / name)
    assert mark_local_only(run_dir, "refusal")
    put(world["box"] / "results" / "exp12_steer" / "20261206-070000_other_pick" / "summary.json")
    box(world, "pull")
    assert not (world["vps"] / "results" / "exp12_steer" / run_dir.name).exists()
    assert (world["vps"] / "results" / "exp12_steer" / "20261206-070000_other_pick" / "summary.json").exists()


def test_setup_falls_back_to_a_bundle_when_the_box_cannot_clone_origin_and_sync_follows_it(world):
    """A private GitHub origin: the box has no credentials, so its clone fails (here: nothing listens), and setup ships
    the branch as a bundle; sync then re-ships it, including a branch the box has not seen."""
    git = ["git", "-C", str(world["vps"])]
    subprocess.run([*git, "remote", "add", "origin", "https://127.0.0.1:9/private.git"], check=True, env=world["env"])
    r = box(world, "setup")
    assert "falling back to a bundle" in r.stderr and (world["box"] / ".git").is_dir()
    box_git = ["git", "-C", str(world["box"])]
    origin = subprocess.run([*box_git, "remote", "get-url", "origin"], capture_output=True, text=True, check=True)
    assert origin.stdout.strip() == f"{world['box']}.bundle"
    subprocess.run([*git, "checkout", "-qb", "feature"], check=True, env=world["env"])
    put(world["vps"] / "configs" / "plans" / "week1.yaml", "jobs: []\n")
    commit(world, "week1")
    box(world, "sync")
    head = subprocess.run([*box_git, "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, check=True)
    assert head.stdout.strip() == "feature" and (world["box"] / "configs" / "plans" / "week1.yaml").exists()


def test_run_starts_a_one_off_job_with_the_box_env(world):
    box(world, "setup")
    box(world, "run", "testmodel", "make test-model")
    (started,) = world["bin"].glob("started_col-testmodel-*")
    _, where, cmd = started.read_text().splitlines()
    assert where == str(world["box"]) and ". ./.env" in cmd and cmd.endswith("make test-model")
    assert "letters" in box(world, "run", "a b", "true", ok=False).stderr


@pytest.mark.skipif(not shutil.which("tmux"), reason="no tmux")
def test_lanes_warns_while_an_explore_kernel_is_live(world):
    box(world, "setup")
    assert "explore kernel" not in box(world, "lanes", "configs/plans/day1.yaml").stderr
    subprocess.run(["tmux", "new-session", "-d", "-s", "col-kernel-k1", "sleep 60"], env=world["env"], check=True)
    for started in world["bin"].glob("started_col-lanes-*"):
        started.unlink()  # run_job.sh refuses a name it has seen
    r = box(world, "lanes", "configs/plans/day1.yaml")  # a warning, not a refusal
    assert "explore kernel(s) live on the box: col-kernel-k1" in r.stderr and "kernel stop" in r.stderr


@pytest.mark.skipif(not shutil.which("tmux"), reason="no tmux")
def test_kernel_wrappers_drive_a_real_kernel_on_the_fake_box(world):
    """box.sh kernel end to end: a real IPython kernel in tmux session col-kernel-NAME in the box checkout, code and
    cards streamed over stdin, rerun as a run_job.sh job, stop; pull copies the notebook, never the connection file."""
    put(world["vps"] / "scripts" / "kernel.py", (ROOT / "scripts" / "kernel.py").read_text())
    commit(world, "kernel.py")
    box(world, "setup")
    r = box(world, "kernel", "start", "k1", "--question", "does it run?")
    assert "live: True" in r.stdout and "tmux session col-kernel-k1" in r.stdout
    assert "already runs" in box(world, "kernel", "start", "k1", ok=False).stderr
    code = put(world["tmp"] / "cell.py", "x = 41\nprint('hi', x + 1)\n")
    assert box(world, "kernel", "exec", "k1", str(code), "--prediction", "prints hi 42").stdout == "hi 42\n"
    r = subprocess.run(["bash", str(world["vps"] / "scripts" / "box.sh"), "kernel", "exec", "k1"], input="1 / 0",
                       env=world["env"], capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 1 and "ZeroDivisionError" in r.stdout
    card = put(world["tmp"] / "card.md", "".join(f"{f}: x\n" for f in ("Question", "Prediction", "Ran", "Result",
                                                                        "Figures", "Examples", "Next")))  # fmt: skip
    assert "card_1.md" in box(world, "kernel", "card", "k1", str(card)).stdout
    assert "cells: 2" in box(world, "kernel", "status", "k1").stdout
    assert "k1: live, 2 cells, 1 cards" in box(world, "kernel", "list").stdout
    box(world, "kernel", "rerun", "k1")
    (started,) = world["bin"].glob("started_col-kernel-rerun-k1-*")
    assert started.read_text().splitlines()[2].endswith("exec uv run python scripts/kernel.py rerun k1")
    assert "stopped" in box(world, "kernel", "stop", "k1").stdout
    gone = subprocess.run(["tmux", "has-session", "-t", "=col-kernel-k1"], env=world["env"], capture_output=True)
    assert gone.returncode != 0 and "k1: stopped" in box(world, "kernel", "list").stdout
    box(world, "pull")
    (nb,) = (world["vps"] / "runs" / "explore").glob("*_k1/notebook.ipynb")
    assert "prints hi 42" in nb.read_text() and not (world["vps"] / "runs" / "explore" / ".kernels").exists()
