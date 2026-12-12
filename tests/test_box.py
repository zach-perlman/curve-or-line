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
    assert sorted(env_lines) == ["HF_TOKEN=hf_secret_value", "WANDB_API_KEY=wandb_secret_value", "WANDB_MODE=offline"]
    assert oct((world["box"] / ".env").stat().st_mode & 0o777) == "0o600"
    (started,) = world["bin"].glob("started_col-setup-*")
    _, where, cmd = started.read_text().splitlines()
    assert where == str(world["box"]) and cmd == "SESSION=session1 bash infra/setup_box.sh"
    put(world["box"] / ".env", "HF_HOME=/workspace/hf\nHF_TOKEN=old\n")
    box(world, "setup")  # a re-run keeps setup_box's lines and refreshes the two secrets
    assert sorted((world["box"] / ".env").read_text().split()) == [
        "HF_HOME=/workspace/hf", "HF_TOKEN=hf_secret_value", "WANDB_API_KEY=wandb_secret_value",
        "WANDB_MODE=offline"]  # fmt: skip


def test_setup_strips_quotes_from_the_secrets(world):
    """KEY="v" and KEY='v' in ~/.env reach the box .env as KEY=v (the Makefile's `include .env` keeps quotes as part
    of the value); an empty quoted value counts as missing; no value is ever printed (box() checks the output)."""
    home_env = world["tmp"] / "home" / ".env"
    put(home_env, 'HF_TOKEN="hf_secret_value"\nWANDB_API_KEY=\'wandb_secret_value\'  \nOTHER="x"\n')
    r = box(world, "setup")
    assert "missing" not in r.stderr
    assert sorted((world["box"] / ".env").read_text().split()) == [
        "HF_TOKEN=hf_secret_value", "WANDB_API_KEY=wandb_secret_value", "WANDB_MODE=offline"]  # fmt: skip
    put(home_env, 'HF_TOKEN=""\nWANDB_API_KEY="wandb_secret=value"\n')
    r = box(world, "setup")
    assert "HF_TOKEN is missing or empty" in r.stderr and "WANDB_API_KEY is missing" not in r.stderr
    assert "WANDB_API_KEY=wandb_secret=value" in (world["box"] / ".env").read_text().split()


def test_sync_fast_forwards_and_refuses_a_dirty_box(world):
    box(world, "setup")
    put(world["vps"] / "configs" / "plans" / "known_curves.yaml", "jobs: []\n")
    subprocess.run(["git", "add", "."], cwd=world["vps"], check=True, env=world["env"])
    subprocess.run(["git", "commit", "-qm", "known_curves"], cwd=world["vps"], check=True, env=world["env"])
    box(world, "sync")
    assert (world["box"] / "configs" / "plans" / "known_curves.yaml").exists()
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
    assert "export WANDB_MODE=offline" in cmd  # W&B offline on the box; pull syncs from the VPS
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
        "results/exp03_budget_gate/20261206-010000_budget_qwen38/summary.json",
        "results/exp08_refusal_gate/20261206-020000_measure_qwen38/summary.json",
        "results/exp08_refusal_gate/20261206-020000_measure_qwen38/gate_note.md",
        "runs/explore/exp10_harvest/20261206-030000_e2_harvest/acts_meta.json",
        "log/lanes-day1-20261206-010000.log",
        "cache/check_cache_qwen3.8-27b.json",
        "runs/explore/exp08_refusal_gate/20261206-060000_e5_refusal/sub/rates.json",  # not a completion file
        "runs/explore/20261206-070000_Refusal_look/manifest.json",
    ]
    local = [
        "results/exp02_examples/20261206-040000_examples_qwen38/examples.html",  # LOCAL_ONLY.txt beside it
        "results/exp02_examples/20261206-040000_examples_qwen38/LOCAL_ONLY.txt",
        "results/exp08_refusal_gate/20261206-020000_measure_qwen38/completions.jsonl",
        "results/exp08_refusal_gate/20261206-020000_measure_qwen38/main_samples.jsonl",
        "results/exp08_refusal_gate/20261206-020000_measure_qwen38/guard_requests.jsonl",
        "results/exp08_refusal_gate/20261206-020000_measure_qwen38/handlabel.csv",
        "results/exp12_steer/20261206-050000_refusal_qwen38_pick/steer_samples.jsonl",
        "runs/explore/exp08_refusal_gate/20261206-060000_e5_refusal/completions.jsonl",  # explore runs sit one level deeper
        "runs/explore/exp08_refusal_gate/20261206-060000_e5_refusal/sub/completions.jsonl",  # nested, any depth
        "results/exp08_refusal_gate/20261206-020000_x/sub/deeper/main_samples.jsonl",
        "results/Exp08_Refusal_Gate/20261206-020000_y/completions.jsonl",  # any case
        "runs/explore/20261206-070000_Refusal_look/completions.jsonl",  # a kernel named Refusal_look, no marker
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
    put(world["vps"] / "configs" / "plans" / "known_curves.yaml", "jobs: []\n")
    commit(world, "known_curves")
    box(world, "sync")
    head = subprocess.run([*box_git, "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, check=True)
    assert head.stdout.strip() == "feature" and (world["box"] / "configs" / "plans" / "known_curves.yaml").exists()


def _head(repo: Path) -> str:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()  # fmt: skip


def test_sync_ships_a_bundle_when_origin_lacks_the_commit(world):
    """A box cloned from a network origin (GitHub) that lacks this checkout's commit (committed, not pushed) or its
    branch: sync ships them as a bundle and ends at this checkout's commit, instead of leaving the box behind."""
    env, vps, b = world["env"], world["vps"], world["box"]
    bare = world["tmp"] / "origin.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(vps), str(bare)], check=True, env=env)
    subprocess.run(["git", "clone", "-q", str(bare), str(b)], check=True, env=env)  # as setup's network clone
    put(vps / "jobs" / "x.yaml", "id: x\n")
    commit(world, "confirm spec")  # committed on the VPS, not pushed
    r = box(world, "sync")
    assert "not pushed yet" in r.stderr and "bundle" in r.stderr and _head(b) == _head(vps)
    box(world, "lanes", "configs/plans/day1.yaml")  # the box is at this commit: lanes starts
    subprocess.run(["git", "-C", str(vps), "checkout", "-qb", "feature"], check=True, env=env)  # never pushed
    put(vps / "jobs" / "y.yaml", "id: y\n")
    commit(world, "feature spec")
    box(world, "sync")
    head = subprocess.run(["git", "-C", str(b), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True)
    assert head.stdout.strip() == "feature" and _head(b) == _head(vps)
    put(vps / "jobs" / "z.yaml", "id: z\n")
    commit(world, "pushed spec")
    subprocess.run(["git", "-C", str(vps), "push", "-q", str(bare), "feature"], check=True, env=env)
    r = box(world, "sync")  # origin has it now: no bundle
    assert "bundle" not in r.stderr and _head(b) == _head(vps)


def test_sync_fails_unless_the_box_ends_at_this_commit(world):
    """A box branch ahead of this checkout (a commit made on the box): the fast-forward is a no-op and sync fails,
    saying so, rather than leave the box at a commit the VPS does not have."""
    box(world, "setup")
    put(world["box"] / "boxonly.txt")
    subprocess.run(["git", "-C", str(world["box"]), "add", "."], check=True, env=world["env"])
    subprocess.run(["git", "-C", str(world["box"]), "commit", "-qm", "on the box"], check=True, env=world["env"])
    r = box(world, "sync", ok=False)
    assert "after sync" in r.stderr and "git push" in r.stderr and _head(world["box"]) != _head(world["vps"])


def test_kernel_start_refuses_unless_the_box_is_at_this_commit(world):
    box(world, "setup")
    put(world["vps"] / "x.txt")
    commit(world, "x")  # not synced
    r = box(world, "kernel", "start", "k1", ok=False)
    assert "box.sh sync" in r.stderr and not (world["box"] / "runs" / "explore").exists()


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


FAKE_WANDB = """#!/usr/bin/env bash
# wandb sync DIR...: records the dirs and whether a key came through the environment, marks each run synced
[ "$1" = sync ] || exit 2
shift
printf '%s\\n' "$@" >> "$(dirname "$0")/wandb_synced"
[ -n "${WANDB_API_KEY:-}" ] && echo yes >> "$(dirname "$0")/wandb_key_seen"
for d in "$@"; do for f in "$d"/*.wandb; do touch "$f.synced"; done; done
echo "Syncing: https://wandb.ai/someone/curve-or-line/runs/abc ... done."
"""


def test_pull_syncs_offline_wandb_runs_once_and_skips_without_a_key_or_cli(world):
    """The box runs W&B offline; pull syncs each pulled offline run from the VPS (the key from ~/.env, through the
    environment only), once; never a local-only run's; without a key or the CLI it says so and the pull succeeds."""
    put(world["bin"] / "wandb", FAKE_WANDB).chmod(0o755)
    b, vps = world["box"], world["vps"]
    run = "results/exp03_budget_gate/20261206-010000_budget_qwen38"
    put(b / run / "summary.json")
    put(b / run / "wandb" / "offline-run-20261206_010000-abc" / "run-abc.wandb")
    local = "results/exp08_refusal_gate/20261206-020000_measure_qwen38"
    put(b / local / "LOCAL_ONLY.txt")
    put(b / local / "wandb" / "offline-run-20261206_020000-def" / "run-def.wandb")
    r = box(world, "pull")
    synced = (world["bin"] / "wandb_synced").read_text().split()
    assert synced == [str(vps / run / "wandb" / "offline-run-20261206_010000-abc")] and "W&B: syncing 1" in r.stdout
    assert (world["bin"] / "wandb_key_seen").read_text() == "yes\n"  # the key reached wandb, never the output
    box(world, "pull")  # synced runs are not synced again
    assert (world["bin"] / "wandb_synced").read_text().split() == synced
    put(b / "results/exp03_budget_gate/20261206-030000_x/wandb/offline-run-20261206_030000-ghi/run-ghi.wandb")
    put(world["tmp"] / "home" / ".env", "HF_TOKEN=hf_secret_value\n")
    assert "no WANDB_API_KEY" in box(world, "pull").stderr  # skipped, the pull itself succeeded
    nocli = {**world, "env": {**world["env"], "WANDB_BIN": str(world["tmp"] / "nope"), "WANDB_API_KEY": "k_secret"}}
    assert "no wandb CLI" in box(nocli, "pull").stderr


@pytest.mark.skipif(not shutil.which("tmux"), reason="no tmux")
def test_predestroy_says_what_destroying_the_box_would_lose(world):
    """Predestroy lists OK / NOT OK and exits 1 unless every run is pulled (summary.json sizes match), every
    local-only run has a numbers dir beside it and that is pulled, nothing is left to pull, no explore kernel is live
    and no job runs."""
    from curveline.run import mark_local_only, numbers_dir, write_numbers

    b, env = world["box"], world["env"]
    (b / ".git").mkdir(parents=True)
    run = b / "results/exp03_budget_gate/20261206-010000_budget_qwen38"
    for name in ("manifest.json", "summary.json", "done.json"):
        put(run / name, "{}\n")
    local = b / "results/exp08_refusal_gate/20261206-020000_measure_qwen38"
    put(local / "manifest.json", "{}\n")
    mark_local_only(local, "refusal")
    put(local / "completions.jsonl", '{"completion": "text"}\n')
    write_numbers(local, "rows.jsonl", [{"row_id": "a#0", "refusal": True}])
    write_numbers(local / "rerun", "x.jsonl", [{"id": "a"}])  # a kernel rerun's: inside the local-only dir, stays
    r = box(world, "predestroy", ok=False)
    assert "NOT OK  results/exp03_budget_gate/20261206-010000_budget_qwen38: not on the VPS" in r.stdout
    assert "rows.jsonl: not pulled" in r.stdout and "file(s) not pulled yet" in r.stdout and "NOT OK" in r.stderr
    assert "OK      no explore kernel live" in r.stdout and "OK      no job running" in r.stdout
    box(world, "pull")
    r = box(world, "predestroy")
    assert "NOT OK" not in r.stdout and "2 run dirs pulled; 1 local-only, with 1 numbers files pulled" in r.stdout
    assert "nothing left to pull" in r.stdout and not (world["vps"] / local.relative_to(b)).exists()
    put(run / "summary.json", '{"more": 1}\n')  # the box's summary changed after the pull
    assert "summary.json is 12 bytes on the box, 3 here" in box(world, "predestroy", ok=False).stdout
    box(world, "pull")
    old = b / "results/exp08_refusal_gate/20261205-020000_measure_qwen38"  # an older local-only run: no numbers dir
    put(old / "manifest.json", "{}\n")
    mark_local_only(old, "refusal")
    assert f"{old.name}.numbers/ beside it on the box" in box(world, "predestroy", ok=False).stdout
    numbers_dir(old).mkdir()
    put(numbers_dir(old) / "manifest.json", "{}\n")
    box(world, "pull")
    box(world, "predestroy")
    runs = world["tmp"] / "runs"
    subprocess.run(["tmux", "new-session", "-d", "-s", "col-kernel-k1", "sleep 60"], env=env, check=True)
    subprocess.run(["tmux", "new-session", "-d", "-s", "col-lanes-day1-1210-0100", "sleep 60"], env=env, check=True)
    put(runs / "col-lanes-day1-1210-0100.log", "START\nplan running\n")
    subprocess.run(["tmux", "new-session", "-d", "-s", "col-setup-1210-0000", "sleep 60"], env=env, check=True)
    put(runs / "col-setup-1210-0000.log", "done\nEXIT 0 2026-12-10T00:10:00\n")
    subprocess.run(["tmux", "new-session", "-d", "-s", "ssh_tmux", "sleep 60"], env=env, check=True)  # Vast's own
    out = box(world, "predestroy", ok=False).stdout
    assert "NOT OK  explore kernel(s) live: col-kernel-k1" in out
    assert "NOT OK  job(s) running: col-lanes-day1-1210-0100 (" in out  # finished jobs and other sessions: not listed


@pytest.mark.parametrize("one_line", [False, True])
def test_predestroy_sees_lane_jobs_left_running_by_a_dead_runner(world, one_line):
    """A runner killed by SIGKILL leaves its jobs' process groups running; the lock still names them (lanes writes it
    with indent 2), and predestroy checks each group, as lanes.check_lock does, not only the runner's pid."""
    import json

    b = world["box"]
    (b / ".git").mkdir(parents=True)
    job = subprocess.Popen(["sleep", "120"], start_new_session=True)  # its own process group, as lanes starts jobs
    dead = subprocess.Popen(["true"])
    dead.wait()
    lock = {"pid": dead.pid, "plan": "day1", "since": "x", "jobs": {"budget_gate_qwen38": job.pid, "gone": dead.pid}}
    put(b / "log" / "lanes.lock", json.dumps(lock, indent=None if one_line else 2))
    try:
        out = box(world, "predestroy", ok=False).stdout
        assert f"NOT OK  job(s) running: lanes-job:budget_gate_qwen38(pgid-{job.pid}) (" in out
        assert "gone" not in out and "lanes-runner" not in out
    finally:
        job.kill()
        job.wait()
    assert "OK      no job running" in box(world, "predestroy").stdout


def test_pins_copies_the_box_revisions_and_shows_the_diff(world):
    box(world, "setup", "session1")
    put(world["box"] / "configs" / "revisions.json", '{"qwen38": "abc123"}\n')
    r = box(world, "pins")
    assert (world["vps"] / "configs" / "revisions.json").read_text() == '{"qwen38": "abc123"}\n'
    assert "commit" in r.stdout
    (world["box"] / "configs" / "revisions.json").unlink()
    assert "make pin" in box(world, "pins", ok=False).stderr


def _sandbox_bin(tmp: Path, real: tuple[str, ...], stubs: dict[str, str]) -> Path:
    """A PATH of its own: links to the real tools named, and stub scripts (name -> body)."""
    bin_ = tmp / "sbin"
    bin_.mkdir()
    for name in real:
        path = shutil.which(name)
        assert path, name
        (bin_ / name).symlink_to(path)
    for name, body in stubs.items():
        put(bin_ / name, f"#!/bin/bash\n{body}\n").chmod(0o755)
    return bin_


def test_setup_box_installs_make_and_build_essential_only_when_missing(tmp_path):
    """setup_box.sh installs make and build-essential (gcc, g++) with apt-get when the image lacks them, and runs no
    apt-get once they are there; nvidia-smi fails here, so the script stops right after the installs."""
    log = tmp_path / "apt.log"
    stubs = {"apt-get": f'echo "$*" >> {log}', "sudo": 'exec "$@"', "nvidia-smi": "exit 1",
             **{t: "exit 0" for t in ("tmux", "git", "curl")}}  # fmt: skip
    bin_ = _sandbox_bin(tmp_path, ("id", "env", "mkdir", "df", "awk"), stubs)
    env = {"PATH": str(bin_), "HOME": str(tmp_path), "PERSIST": str(tmp_path), "HF_HOME": str(tmp_path / "hf"),
           "UV_CACHE_DIR": str(tmp_path / "uv")}  # fmt: skip
    script = str(ROOT / "infra" / "setup_box.sh")
    r = subprocess.run(["/bin/bash", script], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode == 1 and "nvidia-smi failed" in r.stderr, r.stderr
    assert log.read_text().splitlines() == ["update -qq", "install -y -qq make build-essential"]
    for t in ("make", "gcc", "g++"):
        put(bin_ / t, "#!/bin/bash\nexit 0\n").chmod(0o755)
    log.unlink()
    r = subprocess.run(["/bin/bash", script], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode == 1 and "nvidia-smi failed" in r.stderr and not log.exists()  # idempotent: nothing to do


def test_gpu_bootstrap_checks_cuda_with_nvidia_smi_not_the_system_python(tmp_path):
    """gpu_bootstrap.sh (here with /root and /workspace moved into tmp) never runs the system python: a plain CUDA
    image without torch passes on nvidia-smi alone, and a box whose nvidia-smi fails stops with a message."""
    text = (ROOT / "infra" / "gpu_bootstrap.sh").read_text()
    root, ws = tmp_path / "root", tmp_path / "workspace"
    root.mkdir()
    put(root / ".env", "HF_TOKEN=x\n")
    script = put(tmp_path / "gpu_bootstrap.sh", text.replace("/root", str(root)).replace("/workspace", str(ws)))
    used = tmp_path / "python_used"
    stubs = {"python3": f"touch {used}; exit 1", "pip": f"touch {used}; exit 1", "tmux": "exit 0", "rsync": "exit 0",
             "nvidia-smi": "echo 'NVIDIA H200, 143771 MiB, 580.95'"}  # fmt: skip
    bin_ = _sandbox_bin(tmp_path, ("chmod", "touch", "mkdir", "cat", "sed"), stubs)
    r = subprocess.run(["/bin/bash", str(script)], env={"PATH": str(bin_)}, capture_output=True, text=True)
    assert r.returncode == 0 and "ready: NVIDIA H200, 143771 MiB" in r.stdout, r.stderr
    assert not used.exists() and (root / "run_job.sh").exists() and (ws / "hf_cache").is_dir()
    put(bin_ / "nvidia-smi", "#!/bin/bash\nexit 9\n")
    r = subprocess.run(["/bin/bash", str(script)], env={"PATH": str(bin_)}, capture_output=True, text=True)
    assert r.returncode == 1 and "nvidia-smi failed" in r.stderr and not used.exists()
