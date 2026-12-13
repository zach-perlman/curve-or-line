"""Run a plan of job specs side by side on one GPU: lanes of jobs, each started only when its memory fits.

    uv run python -m curveline.lanes configs/plans/day1.yaml [--dry-run | --check] [--skip-done] [--smoke]
    make lanes PLAN=configs/plans/day1.yaml       (the same in a detached tmux session, log in log/)

Plan (YAML; configs/plans/):
    session: session1      the prefetch list (configs/prefetch.txt), downloaded in the background in file order
    headroom_gb: 6         memory kept free on the card at all times
    cpu_threads: 16        BLAS/OpenMP threads for CPU jobs (default: all cores but 4)
    stall_min: 30          fail a GPU job that finds no room with nothing else of the plan on the card (0 = never)
    jobs:                  in priority order; a path, a glob, or {job, after: [ids], needs: [model keys], lane},
                           or {check_cache: <model key>, gpu_gb}: scripts/check_cache.py as a job (below)
Lanes. Every job goes to one lane; a lane runs one job at a time, the earliest-listed one that is ready.
    big    models with >= 40 GB of weights (Qwen3.8-27B, Gemma-4-31B): one at a time, so two big models never share
           the card, and vLLM sampling of a big model runs here too
    small  the other models (Gemma-2-9B, Qwen3-8B-Base, Qwen3.5-0.8B), beside whatever the big lane runs
    cpu    gpu_gb: 0 (geometry, analysis): no GPU visible (CUDA_VISIBLE_DEVICES=""), threads capped at cpu_threads
A job is ready when
    1. its models are downloaded (spec.model, plus `needs`), when the plan names a session; a CPU job needs its
       model only when it runs it on the CPU (params.device: cpu);
    2. its dependencies finished ok: those in `after`, the plan's exp00 sanity run of its model, the plan's cache
       check of its model (exp12 jobs), and any plan job whose id its params name as a run anywhere in params,
       task_params included (a glob such as runs/explore/exp10_harvest/*_<id>, or kept_from / answers_from);
    3. for a GPU job, the card has room: nvidia-smi's free memory minus headroom covers its gpu_gb, and the gpu_gb of
       the running GPU jobs plus its own stays within the card's total minus headroom (a job still loading has not
       allocated yet, so free memory alone would overbook). A job without gpu_gb takes the whole card.
What may share the card (an H200 shows ~140 GiB; GiB of bf16 weights in brackets), and why:
    big + small     Qwen3.8-27B (52) or Gemma-4-31B-it (58) with Gemma-2-9B (17), Qwen3-8B-Base (15) or the 0.8B:
                    at most ~85 + ~30 + headroom, well inside the card. Small jobs are short (sanity, controls), so
                    they fill the big job's load time, CPU phases and tokenisation rather than compete for long.
    not big + big   Qwen3.8 and Gemma-4 together hold 110 GiB of weights before activations, KV caches and two CUDA
                    contexts, and both are bandwidth-bound: one lane, one at a time.
    vLLM            sampling a big model runs in the big lane, its gpu_memory_utilization set from the job's gpu_gb
                    (curveline.gpu): exp07 / exp08 declare 128 (their plans hold no small-lane job, so they run
                    alone and vLLM gets the KV room), the confidence_bins and refusal_bins explore specs 110 (day1.yaml's small sanity jobs, <= 22,
                    still fit beside them); the guard (1.5 GiB) runs inside such a job, after the sampling.
    cpu             geometry and analysis use no GPU at all and run beside everything.
Sharing pays when one job leaves the card idle; it does not create compute: two decoders on one card split its
bandwidth. The big wins are the prefix cache (perf) and overlapping downloads, CPU stages and small jobs with GPU work.
Cache check. Every exp12 job runs on the prompt cache (passes.USE_CACHE), which scripts/check_cache.py must have
passed on the box for that model first: put {check_cache: <model>, gpu_gb: 80} in the plan (exp12 jobs on the model
wait for it and are skipped if it fails), or have cache/check_cache_<model>.json from an earlier session say passed.
The preflight refuses an exp12 job with neither, unless CURVELINE_NO_CACHE=1 (whole-prompt passes; then the checks in
the plan are skipped as not needed).
Merged plans: `python -m curveline.lanes a.yaml b.yaml` (make lanes PLAN="a.yaml b.yaml") runs both as one plan;
a job both list runs once. The session plans use it to swap the budget chain between the lead and the replica model.
Positive controls: an exp13 job's params.positive_control.run (an exp01 run: months on Qwen3.8 / Gemma-4, line
position on Gemma-2-9B for budget and lists) is OPTIONAL (descriptive): when the plan makes it, the analysis waits
for it to end and goes on whether it failed or not (Job.optional); when it does not, nothing is checked, and exp13
attaches its results if a finished run is there.
Conditions: `when: gate_b` on an entry skips the job as "not_needed" when its spec's params.readout_from (Gate B,
an exp03 run) recommends no budget readout; its dependants go on (budget steering stops, the rest of the plan runs).
A failed dependency or download skips the jobs that need it; everything else goes on. GPU jobs run with their torch
allocator capped at gpu_gb (curveline.gpu), so one that outgrows its declaration fails alone. Each job is
`python -m curveline.run <spec>`; its output goes to log/<stamp>_<plan>/<id>.log, and summary.json plus gpu.tsv
(memory over time, for calibrating gpu_gb) go to the same folder. The runner ends when every job and download has
finished: read the gate notes, then stop the box.
Stopping. Ctrl-C, SIGTERM and SIGHUP stop every running job's process group, and every process it started (a
vLLM EngineCore that outlives SIGTERM: SIGKILL after the grace), before the runner exits. log/lanes.lock
(the runner's pid and its jobs' process groups) refuses a second runner on the tree, and a restart after a runner
died while its jobs still run. A ready GPU job that finds no room with nothing else of the plan on the card fails as
"stalled" after stall_min minutes (plan key or --stall-min, default 30; 0 = never).
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import glob
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from curveline import gpu, io
from curveline.models import revisions
from curveline.run import JobSpec, check_committed, check_proposed, load_spec, proposed_warning, run_base

ROOT = Path(__file__).resolve().parents[2]
PREFETCH_LIST = ROOT / "configs" / "prefetch.txt"
BIG_GB = 40.0
LANES = ("big", "small", "cpu")
SANITY = "exp00_sanity"
FINISHED_OK = ("ok", "done", "not_needed")  # done: --skip-done found an ok run of this spec; not_needed: its condition
# (when) says the job has nothing to do (Gate B "none"), which is an outcome, not a failure: dependants go on
FAILED = ("error", "skipped", "stalled")  # stalled: a ready GPU job that never got room (stall_min), see Lanes.step
PLAN_KEYS = {"session", "headroom_gb", "cpu_threads", "stall_min", "jobs"}
STALL_MIN = 30.0  # default stall timeout (minutes); plan key stall_min or --stall-min, 0 = wait forever
LOCK = Path("log") / "lanes.lock"  # one runner per tree: its pid and its jobs' process groups
ENTRY_KEYS = {"job", "after", "needs", "lane", "when"}
WHEN = ("gate_b",)  # entry conditions: "gate_b" = skip when the spec's params.readout_from (Gate B) recommends none
GATE_B_NONE = (None, "none")
CHECK_KEYS = {"check_cache", "gpu_gb", "after"}
CACHED_EXPS = ("exp12_steer",)  # jobs that run on the prompt cache, so on a passed box check
NO_CACHE = "CURVELINE_NO_CACHE"
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


@dataclass(frozen=True)
class Model:
    key: str
    disk_gb: float
    weights_gb: float
    sessions: tuple[str, ...]


def model_table(path: Path = PREFETCH_LIST) -> dict[str, Model]:
    """configs/prefetch.txt: key, GB on disk, GB of bf16 weights, sessions; '#' starts a comment."""
    out: dict[str, Model] = {}
    for n, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 3:
            raise ValueError(f"{path}:{n}: expected 'key disk_gb weights_gb [sessions...]', got {raw!r}")
        out[parts[0]] = Model(parts[0], float(parts[1]), float(parts[2]), tuple(parts[3:]))
    return out


def session_models(name: str, path: Path = PREFETCH_LIST) -> list[str]:
    """The keys of one session, in download order."""
    keys = [m.key for m in model_table(path).values() if name in m.sessions]
    if not keys:
        raise ValueError(f"no session {name!r} in {path}")
    return keys


@dataclass(frozen=True)
class CacheCheck:
    """scripts/check_cache.py for one model, as a plan job (its fields mirror the JobSpec ones the runner reads)."""

    model: str
    gpu_gb: float
    explore: bool = True  # writes cache/check_cache_<model>.json, not a run dir: nothing to commit first
    exp: str = "check_cache"
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return "check_cache_" + re.sub(r"[^A-Za-z0-9]+", "_", self.model).strip("_")

    def report(self, root: Path) -> Path:
        return root / "cache" / f"check_cache_{self.model}.json"


def cache_passed(model: str, root: Path) -> bool:
    """cache/check_cache_<model>.json exists and says passed."""
    path = CacheCheck(model, 0).report(root)
    return path.exists() and bool(io.read_json(path).get("passed"))


@dataclass
class Job:
    path: Path
    spec: JobSpec | CacheCheck
    lane: str
    needs: tuple[str, ...]  # model keys that must be downloaded first
    after: set[str] = field(default_factory=set)  # ids of plan jobs that must finish ok first
    optional: set[str] = field(default_factory=set)  # of those, ids only waited for: their failure blocks nothing
    state: str = "waiting"  # waiting | running | ok | error | stalled | skipped | done | not_needed
    note: str = ""
    proc: Any = None
    log: Path | None = None
    started: float | None = None
    ended: float | None = None
    when: str | None = None  # an entry condition (WHEN), checked when the job is otherwise ready
    stalled_since: float | None = None  # ready, lane free, no other GPU job running, and still no room

    @property
    def id(self) -> str:
        return self.spec.id

    @property
    def source(self) -> tuple[str, str]:
        """What the job runs: its spec file, or the cache check's model (duplicates across merged plans collapse)."""
        return (str(self.path), self.spec.model if isinstance(self.spec, CacheCheck) else "")

    def need_gb(self, card: gpu.Card, headroom_gb: float) -> float:
        return self.spec.gpu_gb if self.spec.gpu_gb is not None else card.total_gb - headroom_gb


@dataclass
class Plan:
    path: Path  # the first plan file; `paths` lists every file merged into this plan
    session: str | None
    downloads: list[str]
    headroom_gb: float
    cpu_threads: int
    jobs: list[Job]
    paths: list[Path] = field(default_factory=list)
    stall_min: float = STALL_MIN

    @property
    def name(self) -> str:
        return "+".join(p.stem for p in self.paths or [self.path])


def lane_of(spec: JobSpec | CacheCheck, table: dict[str, Model]) -> str:
    if spec.gpu_gb == 0:
        return "cpu"
    if spec.model not in table:
        raise ValueError(f"{spec.id}: model {spec.model} is not in configs/prefetch.txt (its size picks the lane)")
    return "big" if table[spec.model].weights_gb >= BIG_GB else "small"


def strings(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from strings(v)
    elif isinstance(obj, list | tuple):
        for v in obj:
            yield from strings(v)


def references(params: dict[str, Any], ids: list[str]) -> set[str]:
    """The ids that params name as a run: the whole string, or a path part ending '_<id>' (run dirs are
    <stamp>_<id>)."""
    values = list(strings(params))
    return {i for i in ids if any(re.search(rf"(?:^|[/_*]){re.escape(i)}(?:$|/)", v) for v in values)}


def _expand(pattern: str, root: Path) -> list[Path]:
    if any(c in pattern for c in "*?["):
        return [Path(p) for p in sorted(glob.glob(str(root / pattern)))]
    path = root / pattern
    return [path] if path.is_file() else []


def _read_plan(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict) or set(raw) - PLAN_KEYS or not raw.get("jobs"):
        raise ValueError(f"{path}: a plan is a mapping of {sorted(PLAN_KEYS)} with a non-empty jobs list")
    return raw


def load_plan(
    path: str | Path | Sequence[str | Path], root: Path = ROOT, table: dict[str, Model] | None = None
) -> Plan:
    """Read a plan (or several, merged in order: the same session, the first file's headroom and threads; a job that
    two files both list runs once), expand its globs, place every job in a lane and work out its dependencies."""
    plan_paths = [Path(path)] if isinstance(path, str | Path) else [Path(p) for p in path]
    raws = [_read_plan(p) for p in plan_paths]
    sessions = {str(r["session"]) for r in raws if r.get("session")}
    if len(sessions) > 1:
        raise ValueError(f"merged plans name different sessions: {sorted(sessions)}")
    raw = {**{k: v for r in reversed(raws) for k, v in r.items()}, "jobs": [e for r in raws for e in r["jobs"]]}
    raw.update({k: raws[0][k] for k in ("headroom_gb", "cpu_threads", "stall_min") if k in raws[0]})
    path = plan_paths[0]
    table = model_table(root / "configs" / "prefetch.txt") if table is None else table
    session = next(iter(sessions), None)
    downloads = session_models(session, root / "configs" / "prefetch.txt") if session else []
    jobs: list[Job] = []
    for entry in raw["jobs"]:
        entry = {"job": entry} if isinstance(entry, str) else dict(entry)
        if "check_cache" in entry:
            if set(entry) - CHECK_KEYS or "gpu_gb" not in entry:
                raise ValueError(f"{path}: a cache check is {{check_cache: <model>, gpu_gb, after}}, got {entry}")
            check = CacheCheck(entry["check_cache"], float(entry["gpu_gb"]))
            script = root / "scripts" / "check_cache.py"
            jobs.append(Job(script, check, lane_of(check, table), (check.model,), set(entry.get("after", []))))
            continue
        if set(entry) - ENTRY_KEYS or "job" not in entry:
            raise ValueError(f"{path}: a job entry is a path or a mapping of {sorted(ENTRY_KEYS)}, got {entry}")
        paths = _expand(entry["job"], root)
        if not paths:
            template = root / str(entry["job"]).replace(".yaml", ".TEMPLATE.yaml")
            hint = f" (write it from {template.name} at the gate that freezes it)" if template.exists() else ""
            raise ValueError(f"{path}: {entry['job']} matches no job spec{hint}")
        for p in paths:
            spec = load_spec(p)
            lane = entry.get("lane") or lane_of(spec, table)
            if lane not in LANES or (lane == "cpu") != (spec.gpu_gb == 0):
                raise ValueError(f"{spec.id}: lane {lane!r} with gpu_gb {spec.gpu_gb} (cpu lane iff gpu_gb: 0)")
            runs_model = lane != "cpu" or spec.params.get("device") == "cpu"
            needs = [*([spec.model] if runs_model else []), *entry.get("needs", [])]
            when = entry.get("when")
            if when is not None and when not in WHEN:
                raise ValueError(f"{spec.id}: when must be one of {WHEN}, got {when!r}")
            jobs.append(Job(p, spec, lane, tuple(dict.fromkeys(needs)), set(entry.get("after", [])), when=when))
    jobs = _dedupe(jobs)
    ids = [j.id for j in jobs]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: a job id appears twice: {sorted({i for i in ids if ids.count(i) > 1})}")
    sanity = {j.spec.model: j.id for j in jobs if j.spec.exp == SANITY}
    checks = {j.spec.model: j.id for j in jobs if isinstance(j.spec, CacheCheck)}
    for j in jobs:
        unknown = j.after - set(ids)
        if unknown:
            raise ValueError(f"{j.id}: after names jobs not in the plan: {sorted(unknown)}")
        missing = [k for k in j.needs if k not in table or (session and k not in downloads)]
        if missing:
            raise ValueError(f"{j.id}: needs {missing}, which session {session!r} does not download")
        if j.spec.exp != SANITY and j.spec.model in sanity:
            j.after.add(sanity[j.spec.model])
        if j.spec.exp in CACHED_EXPS and j.spec.model in checks:
            j.after.add(checks[j.spec.model])
        pc = (j.spec.params.get("positive_control") or {}).get("run")  # exp13's exp01 run: descriptive
        hard = references({k: v for k, v in j.spec.params.items() if k != "positive_control"}, ids) | j.after
        j.optional = (references({"run": pc}, ids) if pc else set()) - hard - {j.id}
        j.after |= references(j.spec.params, ids) - {j.id}
        if j.spec.gpu_gb is not None and j.spec.gpu_gb > gpu.MAX_GB - float(raw.get("headroom_gb", 6)):
            raise ValueError(f"{j.id}: gpu_gb {j.spec.gpu_gb} leaves less than the headroom on the card")
    _check_acyclic(jobs)
    threads = int(raw.get("cpu_threads") or max(1, (os.cpu_count() or 2) - 4))
    stall_min = float(raw.get("stall_min", STALL_MIN))
    return Plan(path, session, downloads, float(raw.get("headroom_gb", 6)), threads, jobs, plan_paths, stall_min)


def _dedupe(jobs: list[Job]) -> list[Job]:
    """One job per source: a spec (or cache check) listed twice, e.g. by two merged plans, runs once, at its first
    place, with the union of its entries' after / needs / when. Two different sources under one id stay, and fail."""
    first: dict[tuple[str, str], Job] = {}
    out: list[Job] = []
    for j in jobs:
        kept = first.get(j.source)
        if kept is None:
            first[j.source] = j
            out.append(j)
            continue
        kept.after |= j.after
        kept.needs = tuple(dict.fromkeys([*kept.needs, *j.needs]))
        kept.when = kept.when or j.when
    return out


def resolve(pattern: str, root: Path) -> Path | None:
    """An earlier run: the dir itself, or the newest match of a glob (from root) whose done.json says ok."""
    path = root / pattern
    if path.is_dir():
        return path
    for d in sorted((Path(p) for p in glob.glob(str(path))), reverse=True):
        done = d / "done.json"
        if done.exists() and io.read_json(done).get("status") == "ok":
            return d
    return None


def gate_b(spec: JobSpec | CacheCheck, root: Path) -> tuple[str, str]:
    """Gate B as the spec reads it (params.readout_from, an exp03 run): ("none" | "go" | "missing" | "n/a", why)."""
    pattern = spec.params.get("readout_from")
    if not pattern:
        return "n/a", "no params.readout_from"
    run = resolve(str(pattern), root)
    if run is None:
        return "missing", f"no finished Gate B run matches {pattern}"
    rec = io.read_json(run / "summary.json").get("recommended_primary") or {}
    if rec.get("readout") in GATE_B_NONE or rec.get("cue") in GATE_B_NONE:
        return "none", f"Gate B ({run.name}) recommends no budget readout: budget steering stops"
    return "go", f"Gate B ({run.name}): {rec.get('cue')} / {rec.get('readout')}"


def _check_acyclic(jobs: list[Job]) -> None:
    by_id = {j.id: j for j in jobs}
    state: dict[str, int] = {}

    def visit(i: str, trail: list[str]) -> None:
        if state.get(i) == 2:
            return
        if state.get(i) == 1:
            raise ValueError(f"dependency cycle: {' -> '.join([*trail, i])}")
        state[i] = 1
        for d in sorted(by_id[i].after):
            visit(d, [*trail, i])
        state[i] = 2

    for j in jobs:
        visit(j.id, [])


def fits(need_gb: float, running_gb: float, card: gpu.Card, headroom_gb: float) -> bool:
    """Room for a job: free memory covers it, and declared budgets (running + it) stay within the card."""
    return card.free_gb - headroom_gb >= need_gb and running_gb + need_gb <= card.total_gb - headroom_gb


def finished_ok(spec: JobSpec | CacheCheck, root: Path, spec_path: Path) -> tuple[Path | None, str]:
    """--skip-done: (the newest run of spec whose done.json says ok, if its manifest's spec_sha256 is spec_path's
    sha256 now; else None and why it runs again, "" when no run finished ok). A cache check: its passed report."""
    if isinstance(spec, CacheCheck):
        return (spec.report(root) if cache_passed(spec.model, root) else None), ""
    for d in sorted((run_base(spec, root) / spec.exp).glob(f"*_{spec.id}"), reverse=True):
        done = d / "done.json"
        if done.exists() and io.read_json(done).get("status") == "ok":
            manifest = d / "manifest.json"
            ran = io.read_json(manifest).get("spec_sha256") if manifest.exists() else None
            now = io.sha256(spec_path)
            if ran == now:
                return d, ""
            return None, (f"its newest ok run {d.name} ran spec sha256 {ran[:12] if ran else '(none recorded)'}, "
                          f"{spec_path.name} is {now[:12]} now")  # fmt: skip
    return None, ""


class Interrupted(KeyboardInterrupt):
    """SIGTERM or SIGHUP to the runner (tmux kill-session, a closed ssh, `kill`): stopped like Ctrl-C."""


def _is_runner(pid: int) -> bool:
    """pid is a live lanes runner (this process, or one whose command line names curveline.lanes)."""
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    cmdline = Path(f"/proc/{pid}/cmdline")
    return not cmdline.exists() or b"curveline.lanes" in cmdline.read_bytes()


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def check_lock(root: Path) -> Path | None:
    """Refuse a second runner on the same tree (it would book the card twice). A lock left by a runner that died
    (SIGKILL, a crash) is stale: ignored unless jobs it started are still running. Returns the stale lock, if any."""
    path = root / LOCK
    if not path.exists():
        return None
    try:
        held = io.read_json(path)
    except (OSError, ValueError):
        return path  # unreadable: a runner died mid-write
    if _is_runner(int(held.get("pid", -1))):
        raise SystemExit(
            f"another lanes runner (pid {held.get('pid')}, plan {held.get('plan')}, since {held.get('since')}) "
            f"holds {path}: wait for it, or stop it (Ctrl-C in its tmux session, or kill {held.get('pid')})"
        )
    alive = {j: g for j, g in (held.get("jobs") or {}).items() if _group_alive(int(g))}
    if alive:
        kill = " ".join(f"-- -{g}" for g in alive.values())
        raise SystemExit(
            f"the runner that wrote {path} (pid {held.get('pid')}) is gone but its jobs still run: {sorted(alive)}. "
            f"Wait for them or stop them (kill -TERM {kill}), then rerun (--skip-done skips the finished ones)"
        )
    return path


class Lanes:
    """The scheduler. Everything that touches the outside (nvidia-smi, processes, the clock) can be replaced."""

    def __init__(
        self,
        plan: Plan,
        root: Path = ROOT,
        *,
        log_dir: Path | None = None,
        smoke: bool = False,
        prefetch: bool = True,
        query: Callable[[], gpu.Card | None] = gpu.query,
        popen: Callable[..., Any] = subprocess.Popen,
        clock: Callable[[], float] = time.time,
        out: Callable[[str], None] = print,
        stall_min: float | None = None,
    ) -> None:
        self.plan, self.root, self.smoke = plan, root, smoke
        self.stall_min = plan.stall_min if stall_min is None else stall_min
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.log_dir = log_dir or root / "log" / f"{stamp}_{plan.name}"
        self.query, self.popen, self.clock, self._out = query, popen, clock, out
        fetch = prefetch and bool(plan.downloads)  # without a session, every model is taken as downloaded
        self.queue = list(plan.downloads) if fetch else []
        self.downloaded: set[str] = set() if fetch else {k for j in plan.jobs for k in j.needs}
        self.failed_downloads: set[str] = set()
        self.fetching: tuple[str, Any] | None = None
        self.t0 = clock()

    def say(self, msg: str) -> None:
        with contextlib.suppress(OSError):  # stdout may be gone (tmux killed, tee dead): never stop the runner
            self._out(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}")

    # --- preflight -------------------------------------------------------------------------------------------------
    def preflight(self, skip_done: bool = False) -> None:
        """Refuse to start what cannot finish: real runs from a dirty tree, confirmatory specs that still say PROPOSED
        (run.check_proposed), GPU jobs without a GPU or too big for it. Warn (never refuse) about the PROPOSED keys
        left in the non-confirmatory specs about to run (gates, harvests, picks: run.proposed_warning)."""
        problems = []
        if not self.smoke:
            for j in self.plan.jobs:
                if not j.spec.explore:
                    try:
                        if isinstance(j.spec, JobSpec):
                            check_proposed(j.path, j.spec)
                        check_committed(j.path, self.root)
                    except SystemExit as e:
                        problems.append(f"{j.id}: {e}")
        real = [j for j in self.plan.jobs if not j.spec.explore and not self.smoke]
        unpinned = [k for k in self.plan.downloads if k not in revisions(self.root / "configs" / "revisions.json")]
        if real and unpinned:  # a download that pins a model mid-plan would dirty the tree under the real runs
            problems.append(
                f"pin {unpinned} first: make pin SESSION={self.plan.session}, commit configs/revisions.json"
            )
        no_cache = os.environ.get(NO_CACHE) == "1"
        checked = {j.spec.model for j in self.plan.jobs if isinstance(j.spec, CacheCheck)}
        for j in self.plan.jobs:
            if isinstance(j.spec, CacheCheck) and no_cache:
                j.state, j.note = "done", f"{NO_CACHE}=1: whole-prompt passes, no cache to check"
            unchecked = j.spec.model not in checked and not cache_passed(j.spec.model, self.root)
            if j.spec.exp in CACHED_EXPS and unchecked and not no_cache and not self.smoke:
                problems.append(
                    f"{j.id}: the prompt cache is unchecked on {j.spec.model}: make check-cache MODEL={j.spec.model} "
                    f"(or add {{check_cache: {j.spec.model}, gpu_gb: 80}} to the plan, or set {NO_CACHE}=1)"
                )
        ids = [j.id for j in self.plan.jobs]
        for j in self.plan.jobs:
            made_here = references({"readout_from": j.spec.params.get("readout_from")}, ids)
            if j.when == "gate_b" and not made_here:  # a Gate B run this plan makes is waited for, not checked
                state, why = gate_b(j.spec, self.root)
                if state == "missing" and not self.smoke:
                    problems.append(f"{j.id}: {why} (run Gate B, exp03, first)")
        gpu_jobs = [j for j in self.plan.jobs if j.lane != "cpu"]
        card = self.query() if gpu_jobs else None
        if gpu_jobs and card is None:
            problems.append(f"no GPU (nvidia-smi) for {len(gpu_jobs)} GPU jobs")
        for j in gpu_jobs:
            if card is not None and j.need_gb(card, self.plan.headroom_gb) > card.total_gb - self.plan.headroom_gb:
                problems.append(f"{j.id}: gpu_gb {j.spec.gpu_gb} > {card.total_gb:.0f} GB card minus headroom")
        if problems:
            raise SystemExit("cannot start the plan:\n  " + "\n  ".join(problems))
        if skip_done:
            for j in (j for j in self.plan.jobs if j.state == "waiting"):
                spec = j.spec if isinstance(j.spec, CacheCheck) else j.spec.model_copy(update={"smoke": self.smoke})
                prior, why = finished_ok(spec, self.root, j.path)
                if prior is not None:
                    j.state, j.note = "done", f"finished earlier: {prior}"
                elif why:
                    self.say(f"--skip-done: {j.id} runs again: {why}")
        for j in self.plan.jobs:
            warning = proposed_warning(j.path, j.spec) if isinstance(j.spec, JobSpec) else None
            if warning and j.state == "waiting":
                self.say(warning)

    # --- one scheduling step ---------------------------------------------------------------------------------------
    def step(self) -> bool:
        """Advance downloads and jobs once; False when nothing is left to do."""
        self._advance_downloads()
        for j in self.plan.jobs:
            if j.state == "running" and j.proc.poll() is not None:
                j.ended, rc = self.clock(), j.proc.returncode
                j.state = "ok" if rc == 0 else "error"
                j.note = "" if rc == 0 else f"exit {rc}"
                self.say(f"{j.state:5s} {j.lane:5s} {j.id} ({(j.ended - (j.started or j.ended)) / 60:.1f} min)")
                self._write_lock()
        self._skip_blocked()
        busy = any(j.state in ("waiting", "running") and j.lane != "cpu" for j in self.plan.jobs)
        card = self.query() if busy else None
        self._record(card)
        for lane in LANES:
            if any(j.state == "running" and j.lane == lane for j in self.plan.jobs):
                continue
            ready = next((j for j in self.plan.jobs if j.lane == lane and self._ready(j)), None)
            if ready is None:
                continue
            if ready.when == "gate_b":
                state, why = gate_b(ready.spec, self.root)
                if state in ("none", "missing"):
                    ready.state, ready.note = ("not_needed" if state == "none" else "skipped"), why
                    self.say(f"{ready.state} {ready.lane} {ready.id}: {why}")
                    continue
            if lane != "cpu":
                if card is None:
                    self._check_stall(ready, card)
                    continue
                running_gb = sum(
                    j.need_gb(card, self.plan.headroom_gb)
                    for j in self.plan.jobs
                    if j.state == "running" and j.lane != "cpu"
                )
                if not fits(ready.need_gb(card, self.plan.headroom_gb), running_gb, card, self.plan.headroom_gb):
                    self._check_stall(ready, card)
                    continue
            self._launch(ready, card)
        active = any(j.state in ("waiting", "running") for j in self.plan.jobs)
        return active or self.fetching is not None or bool(self.queue)

    def _check_stall(self, j: Job, card: gpu.Card | None) -> None:
        """A ready GPU job with no room while no other plan job holds the GPU waits on memory the plan does not
        control (an orphaned job, another process) or on a missing nvidia-smi reading: after stall_min minutes it
        fails as "stalled" (its dependants are skipped) instead of holding a paid card forever. Waiting while other
        plan jobs run is normal and never times out."""
        others = any(x.state == "running" and x.lane != "cpu" for x in self.plan.jobs)
        if others or self.stall_min <= 0:
            j.stalled_since = None
            return
        now = self.clock()
        if j.stalled_since is None:
            j.stalled_since = now
            return
        if now - j.stalled_since < self.stall_min * 60:
            return
        seen = "no nvidia-smi reading" if card is None else f"card free {card.free_gb:.0f}/{card.total_gb:.0f} GB"
        j.state = "stalled"
        j.note = (
            f"stalled: no room for gpu_gb {j.spec.gpu_gb} for {self.stall_min:g} min with no other plan job on the "
            f"GPU ({seen}); check nvidia-smi for processes outside the plan"
        )
        self.say(f"FAIL  {j.lane:5s} {j.id}: {j.note}")

    def _ready(self, j: Job) -> bool:
        if j.state != "waiting" or not set(j.needs) <= self.downloaded:
            return False
        by_id = {x.id: x for x in self.plan.jobs}
        return all(by_id[d].state in FINISHED_OK or (d in j.optional and by_id[d].state in FAILED) for d in j.after)

    def _skip_blocked(self) -> None:
        changed = True
        while changed:  # a skip can block the next job down the chain
            changed = False
            by_id = {x.id: x for x in self.plan.jobs}
            for j in self.plan.jobs:
                if j.state != "waiting":
                    continue
                bad = [d for d in sorted(j.after) if by_id[d].state in FAILED and d not in j.optional]
                lost = [k for k in j.needs if k in self.failed_downloads]
                if bad or lost:
                    j.state, j.note = "skipped", f"blocked by {bad + lost}"
                    self.say(f"skip  {j.lane:5s} {j.id}: {j.note}")
                    changed = True

    def _advance_downloads(self) -> None:
        if self.fetching is not None:
            key, proc = self.fetching
            if proc.poll() is None:
                return
            if proc.returncode == 0:
                self.downloaded.add(key)
                self.say(f"model {key} downloaded")
            else:
                self.failed_downloads.add(key)
                self.say(f"model {key} download FAILED (exit {proc.returncode}); see {self.log_dir / 'prefetch.log'}")
            self.fetching = None
        if self.queue:
            key = self.queue.pop(0)
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with (self.log_dir / "prefetch.log").open("a") as f:
                cmd = [sys.executable, str(self.root / "scripts" / "prefetch.py"), key]
                proc = self.popen(cmd, cwd=self.root, stdout=f, stderr=subprocess.STDOUT, env=self._env(None))
            self.fetching = (key, proc)
            self.say(f"model {key} downloading")

    def _env(self, j: Job | None) -> dict[str, str]:
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        if j is None:
            return env
        if j.lane == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
            env.update(dict.fromkeys(THREAD_VARS, str(self.plan.cpu_threads)))
            return env
        env = gpu.alloc_env(env)  # expandable segments (gpu.py); the cap below still applies
        if j.spec.gpu_gb is not None:
            env[gpu.ENV_ENFORCE] = "1"
            env[gpu.ENV_GPU_GB] = str(j.spec.gpu_gb)  # run.py sets it too; a cache check reads it for its batches
        return env

    def _launch(self, j: Job, card: gpu.Card | None) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        j.log = self.log_dir / f"{j.id}.log"
        if isinstance(j.spec, CacheCheck):
            cmd = [sys.executable, str(j.path), "--model", j.spec.model]
        else:
            cmd = [sys.executable, "-m", "curveline.run", str(j.path), *(["--smoke"] if self.smoke else [])]
        with j.log.open("a") as f:
            j.proc = self.popen(
                cmd, cwd=self.root, stdout=f, stderr=subprocess.STDOUT, env=self._env(j), start_new_session=True
            )
        j.state, j.started, j.stalled_since = "running", self.clock(), None
        self._write_lock()
        mem = "" if card is None else f", gpu_gb {j.spec.gpu_gb}, card free {card.free_gb:.0f}/{card.total_gb:.0f} GB"
        self.say(f"start {j.lane:5s} {j.id} ({j.spec.model}{mem})")

    def _record(self, card: gpu.Card | None) -> None:
        if card is None:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        tsv = self.log_dir / "gpu.tsv"
        new = not tsv.exists()
        running = ",".join(j.id for j in self.plan.jobs if j.state == "running" and j.lane != "cpu")
        with tsv.open("a") as f:
            if new:
                f.write("seconds\tused_gb\tfree_gb\trunning\n")
            f.write(f"{self.clock() - self.t0:.0f}\t{card.used_gb:.1f}\t{card.free_gb:.1f}\t{running}\n")

    # --- the lock ------------------------------------------------------------------------------------------------
    def _write_lock(self) -> None:
        """log/lanes.lock: this runner's pid and the process group of every running job (each job has its own)."""
        if not getattr(self, "_locked", False):
            return
        jobs = {j.id: j.proc.pid for j in self.plan.jobs if j.state == "running" and getattr(j.proc, "pid", None)}
        io.write_json(
            self.root / LOCK, {"pid": os.getpid(), "plan": self.plan.name, "since": self._since, "jobs": jobs}
        )

    def _acquire(self) -> None:
        stale = check_lock(self.root)
        if stale is not None:
            self.say(f"stale lock {stale} (its runner and jobs are gone): taking it over")
        self._since = dt.datetime.now().isoformat(timespec="seconds")
        (self.root / LOCK).parent.mkdir(parents=True, exist_ok=True)
        try:  # O_EXCL: two runners starting at once cannot both take a free lock
            os.close(os.open(self.root / LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            if stale is None:
                raise SystemExit(f"another lanes runner took {self.root / LOCK} just now") from None
        self._locked = True
        self._write_lock()

    def _release(self) -> None:
        if getattr(self, "_locked", False):
            (self.root / LOCK).unlink(missing_ok=True)
            self._locked = False

    # --- the loop, interruption and the summary ------------------------------------------------------------------
    def run(self, poll_s: float = 10.0, sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
        """Run the plan to the end. Ctrl-C, SIGTERM and SIGHUP stop every running job's process group (and the
        download) before the runner exits; only SIGKILL leaves them running, and the lock then names them."""
        self._acquire()
        self.say(f"plan {self.plan.name} -> {self.log_dir}")
        stopping = False

        def on_signal(signum: int, frame: Any) -> None:
            if not stopping:
                raise Interrupted(signal.Signals(signum).name)

        old = {}
        if threading.current_thread() is threading.main_thread():
            old = {sig: signal.signal(sig, on_signal) for sig in (signal.SIGTERM, signal.SIGHUP)}
        try:
            while self.step():
                sleep(poll_s)
        except KeyboardInterrupt as e:
            stopping = True
            self.stop()  # first: stdout may already be gone
            self.say(f"interrupted ({e or 'SIGINT'}): stopped the running jobs and downloads")
            raise
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)
            summary = self.summary()
            if not any(j.state == "running" for j in self.plan.jobs):
                self._release()
        self.say("\n" + table(summary))
        self.say(
            f"summary: {self.log_dir / 'summary.json'}. Every job has finished: read the gate notes, stop the box."
        )
        return summary

    def stop(self, grace_s: float = 30.0) -> None:
        """SIGTERM to every running job's (and the download's) process group and to every process it started,
        then SIGKILL to whatever of them is left after grace_s. The wait is on the whole group and on the processes
        found below the job before any signal, not on the job's own process: a vLLM sampler's EngineCore can outlive
        SIGTERM after its parents exit (2026-12-13: 61 GB left on the card when the foils plan was stopped), and a
        child in its own session is outside the job's group."""
        procs = [j.proc for j in self.plan.jobs if j.state == "running"]
        if self.fetching is not None:
            procs.append(self.fetching[1])
        groups = {int(p.pid) for p in procs if isinstance(getattr(p, "pid", None), int)}
        below = {q: t for g in groups for q, t in _descendants(g).items()}  # first: an orphan loses its parent link
        for p in procs:
            _signal_group(p, signal.SIGTERM)
        for q in _left(set(), below):  # those in other groups (the rest got the group's SIGTERM too)
            _signal_pid(q, signal.SIGTERM)
        deadline = self.clock() + grace_s
        while (any(p.poll() is None for p in procs) or _left(groups, below)) and self.clock() < deadline:
            time.sleep(1)
        for p in procs:
            _signal_group(p, signal.SIGKILL)  # a no-op for a group that is gone
        for q in _left(groups, below):
            _signal_pid(q, signal.SIGKILL)
        end = self.clock() + 10
        while _left(groups, below) and self.clock() < end:
            time.sleep(0.2)
        if left := _left(groups, below):
            self.say(f"still alive after SIGKILL: pids {sorted(left)}")
        for j in self.plan.jobs:
            if j.state == "running":
                j.state, j.note = "error", "interrupted"

    def summary(self) -> dict[str, Any]:
        rows = []
        for j in self.plan.jobs:
            run_dir = _run_dir_from_log(j.log)
            done = run_dir / "done.json" if run_dir else None
            rows.append(
                {
                    "id": j.id,
                    "lane": j.lane,
                    "model": j.spec.model,
                    "state": j.state,
                    "note": j.note,
                    "minutes": round((j.ended - j.started) / 60, 1) if j.started and j.ended else None,
                    "gpu_gb": j.spec.gpu_gb,
                    "gpu_peak_gb": io.read_json(done).get("gpu_peak_gb") if done and done.exists() else None,
                    "run_dir": str(run_dir) if run_dir else None,
                    "log": str(j.log) if j.log else None,
                }
            )
        out = {
            "plan": [str(q) for q in self.plan.paths or [self.plan.path]],
            "hours": round((self.clock() - self.t0) / 3600, 2),
            "downloaded": sorted(self.downloaded),
            "failed_downloads": sorted(self.failed_downloads),
            "jobs": rows,
        }
        io.write_json(self.log_dir / "summary.json", out)
        return out


def table(summary: dict[str, Any]) -> str:
    lines = [f"{'state':8s} {'lane':5s} {'min':>6s}  id / note"]
    for r in summary["jobs"]:
        minutes = "" if r["minutes"] is None else f"{r['minutes']:.1f}"
        lines.append(f"{r['state']:8s} {r['lane']:5s} {minutes:>6s}  {r['id']} {r['note']}".rstrip())
    return "\n".join(lines)


def _signal_group(proc: Any, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError, AttributeError, TypeError):
        os.killpg(proc.pid, sig)


def _signal_pid(pid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.kill(pid, sig)


def _procs() -> dict[int, tuple[int, int, str, int]] | None:
    """pid -> (parent pid, process group, state, start time) of every process (Linux /proc); None without /proc."""
    root = Path("/proc")
    if not (root / "self" / "stat").exists():
        return None
    out: dict[int, tuple[int, int, str, int]] = {}
    for d in root.iterdir():
        if not d.name.isdigit():
            continue
        try:
            f = (d / "stat").read_text().rsplit(")", 1)[1].split()  # the command name may hold spaces and ")"
            out[int(d.name)] = (int(f[1]), int(f[2]), f[0], int(f[19]))
        except (OSError, IndexError, ValueError):
            continue
    return out


def _descendants(pid: int) -> dict[int, int]:
    """Every process below `pid` now, whatever its process group or session: pid -> start time ({} without /proc)."""
    table = _procs() or {}
    kids: dict[int, list[int]] = {}
    for q, (parent, _, _, _) in table.items():
        kids.setdefault(parent, []).append(q)
    out: dict[int, int] = {}
    todo = [pid]
    while todo:
        for c in kids.get(todo.pop(), []):
            if c not in out:
                out[c] = table[c][3]
                todo.append(c)
    return out


def _left(groups: set[int], below: dict[int, int]) -> set[int]:
    """Live processes (not zombies) in the process groups `groups` or among `below` (pid -> start time, so a reused
    pid is not taken for its old process). Without /proc: the groups that still have a member (kill 0)."""
    table = _procs()
    if table is None:
        return {g for g in groups if _group_alive(g)}
    return {q for q, (_, g, state, start) in table.items()
            if state != "Z" and (g in groups or below.get(q) == start)}  # fmt: skip


def _run_dir_from_log(log: Path | None) -> Path | None:
    """The run dir curveline.run logged ("run dir: <path>")."""
    if log is None or not log.exists():
        return None
    found = re.findall(r"run dir: (\S+)", log.read_text(errors="replace"))
    return Path(found[-1]) if found else None


def describe(plan: Plan) -> str:
    """The plan as the runner will schedule it (--dry-run)."""
    lines = [f"plan {plan.name}: session {plan.session} ({', '.join(plan.downloads) or 'no downloads'}), headroom "
             f"{plan.headroom_gb:g} GB, cpu_threads {plan.cpu_threads}"]  # fmt: skip
    for lane in LANES:
        lines.append(f"{lane}:")
        for j in (j for j in plan.jobs if j.lane == lane):
            gb = "whole card (no gpu_gb)" if j.spec.gpu_gb is None else f"{j.spec.gpu_gb:g} GB"
            mode = "explore" if j.spec.explore else "results"
            mode += f" when {j.when}" if j.when else ""
            lines.append(f"  {j.id:40s} {j.spec.model:16s} {gb:>22s}  {mode:7s} after {sorted(j.after) or '-'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m curveline.lanes", description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("plan", type=Path, nargs="+", help="configs/plans/<name>.yaml (several: merged, in order)")
    ap.add_argument("--dry-run", action="store_true", help="print the lanes and dependencies; run nothing")
    ap.add_argument("--check", action="store_true", help="--dry-run plus the preflight checks (git, pins, GPU)")
    ap.add_argument("--skip-done", action="store_true", help="skip jobs whose newest ok run ran the spec file as it "
                    "is now (its manifest's spec_sha256)")  # fmt: skip
    ap.add_argument("--smoke", action="store_true", help="run every job with --smoke (cache/smoke/, no git checks)")
    ap.add_argument("--no-prefetch", action="store_true", help="assume every model is already downloaded")
    ap.add_argument("--poll-s", type=float, default=10.0)
    ap.add_argument("--stall-min", type=float, help=f"fail a GPU job that finds no room this long with nothing else "
                    f"of the plan on the card (default: the plan's stall_min, else {STALL_MIN:g}; 0 = never)")  # fmt: skip
    args = ap.parse_args(argv)
    try:
        plan = load_plan(args.plan)
    except ValueError as e:
        raise SystemExit(f"cannot load the plan: {e}") from None
    print(describe(plan))
    if args.dry_run:
        return
    lanes = Lanes(plan, smoke=args.smoke, prefetch=not args.no_prefetch, stall_min=args.stall_min)
    check_lock(lanes.root)
    lanes.preflight(skip_done=args.skip_done)
    if args.check:
        print("preflight ok")
        return
    summary = lanes.run(poll_s=args.poll_s)
    if any(r["state"] in FAILED for r in summary["jobs"]) or summary["failed_downloads"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
