"""Job runner: one YAML job spec in, one never-overwritten run directory out.

    uv run python -m curveline.run jobs/<exp>/<id>.yaml [--smoke]

Run dir: <base>/<exp>/<YYYYmmdd-HHMMSS>_<id>/, created with exist_ok=False, where <base> is
    results/        a real run: refuses a dirty tree (results/, runs/, cache/ and log/ aside) and an uncommitted spec
    runs/explore/   a spec with `explore: true` (never confirmatory): runs from a dirty tree or an uncommitted spec, and
                    then saves git_status.txt and git_diff.patch (tracked changes plus untracked source files) beside
                    the manifest so the run can be rebuilt
    cache/smoke/    --smoke: no git checks, spec.smoke set (scripts shrink their n)
A confirmatory spec (`confirmatory: true`: the exp12 confirms, exp13, exp14; the field decides, not the file name) is
refused while its file still says PROPOSED anywhere, comments included: a value Zach has not approved
(check_proposed). Pilot, gate, harvest, pick and explore specs (confirmatory: false) and --smoke runs are not refused;
a non-confirmatory spec that still says PROPOSED runs with a WARNING naming the keys (proposed_warning).
Files:
    manifest.json  written BEFORE the experiment starts: spec, spec sha256, git sha + dirty flag, model key + revision,
                   package versions, host, argv, start time, explore, gpu_gb
    done.json      written after it ends: end time, seconds, status ("ok" | "error"), the error, and gpu_peak_gb (the
                   torch allocator's peak, when the job used CUDA itself; calibrates gpu_gb)
    ...            whatever scripts/<exp>.py:main(spec, run_dir) writes
A LOCAL_ONLY run dir (refusal completions: mark_local_only) never leaves the box; its completion-free numbers go to
<run dir>.numbers/ beside it (numbers_dir, write_numbers, export_numbers), which scripts/box.sh pull copies.
W&B: with WANDB_API_KEY set, every run but a smoke run is mirrored to project curve-or-line (run name = run dir
name; config = the manifest's spec, seeds, git and model; done.json and summary.json's scalar leaves at the end;
console capture off; files under <run dir>/wandb/). W&B never fails a run: any error there is a warning. On a box driven
by scripts/box.sh, WANDB_MODE=offline: the files stay in <run dir>/wandb/ and box.sh pull syncs them from the VPS.
gpu_gb (GiB; 0 = CPU only) is the job's peak GPU memory. run.py exports it for sample.run_vllm (vLLM's share of the
card) and, under the lanes runner (curveline.lanes), caps the job's torch allocator at it (curveline.gpu).
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import logging
import os
import platform
import random
import re
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from curveline import gpu, io
from curveline.models import MODELS, pinned

UNTRACKED_OUTPUTS = ("results", "runs", "cache", "log")  # never make a tree dirty: earlier runs' outputs live here
SNAPSHOT_DIRS = ("src", "scripts", "jobs", "configs", "tests", "infra")  # untracked files saved by dirty explore runs
SNAPSHOT_MAX_BYTES = 1_000_000
PACKAGES = (
    "torch",
    "transformers",
    "accelerate",
    "flash-linear-attention",
    "causal-conv1d",
    "numpy",
    "scipy",
    "scikit-learn",
    "pydantic",
    "plotly",
    "huggingface-hub",
)


class Hypothesis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prediction: str
    numbers: dict[str, Any] = Field(default_factory=dict)
    prior: float | None = None


class Deviation(BaseModel):
    """A dated change to an approved spec, written before confirmatory numbers are seen."""

    model_config = ConfigDict(extra="forbid")
    date: dt.date
    note: str


class JobSpec(BaseModel):
    """One pre-registered job (docs/SPEC.md, "run.py and job specs"). Unknown keys are refused."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    exp: str  # scripts/<exp>.py
    model: str  # a key of models.MODELS
    confirmatory: bool = False
    question: str
    why_it_matters: str
    hypotheses: dict[str, Hypothesis] = Field(default_factory=dict)
    decision_rule: str = ""
    controls: list[str] = Field(default_factory=list)
    n: dict[str, Any] = Field(default_factory=dict)
    seeds: list[int] = Field(default_factory=lambda: [0])
    sesoi: dict[str, float] = Field(default_factory=dict)
    kl_budgets: list[float] = Field(default_factory=list)  # nats
    layer_rule: str = ""
    pilot_history: list[Any] = Field(default_factory=list)
    deviations: list[Deviation] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    explore: bool = False  # exploratory: runs/explore/, dirty tree allowed (and saved), never confirmatory
    gpu_gb: float | None = None  # peak GPU memory in GiB (0 = CPU only); None = unknown, so it runs alone in lanes
    smoke: bool = False  # set by the runner (--smoke), never in the YAML

    @field_validator("id")
    @classmethod
    def _id(cls, v: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", v):
            raise ValueError(f"id must be letters, digits, '_', '.', '-', got {v!r}")
        return v

    @field_validator("exp")
    @classmethod
    def _exp(cls, v: str) -> str:
        if not re.fullmatch(r"exp\d{2}_[a-z0-9_]+", v):
            raise ValueError(f"exp must look like exp03_budget_gate, got {v!r}")
        return v

    @field_validator("model")
    @classmethod
    def _model(cls, v: str) -> str:
        if v not in MODELS:
            raise ValueError(f"unknown model {v!r}; one of {sorted(MODELS)}")
        return v

    @field_validator("sesoi")
    @classmethod
    def _sesoi(cls, v: dict[str, float]) -> dict[str, float]:
        if len(v) > 1 or not set(v) <= {"points", "levels", "half_gap"}:
            raise ValueError(
                f"sesoi must be {{points: X}} (rates; X / 100), {{levels: x}} (counts) or {{half_gap: f}} (f x the "
                f"mean behaviour gap between neighbouring training levels, frozen by the pick), got {v!r}"
            )
        return v

    @field_validator("seeds")
    @classmethod
    def _seeds(cls, v: list[int]) -> list[int]:
        if not v:
            raise ValueError("at least one seed")
        return v

    @field_validator("gpu_gb")
    @classmethod
    def _gpu_gb(cls, v: float | None) -> float | None:
        if v is not None and not 0 <= v <= gpu.MAX_GB:
            raise ValueError(f"gpu_gb is the job's peak GPU memory in GiB, 0 (CPU only) to {gpu.MAX_GB}, got {v}")
        return v

    @model_validator(mode="after")
    def _confirmatory(self) -> JobSpec:
        needed = ("hypotheses", "decision_rule", "controls", "n", "sesoi", "kl_budgets", "layer_rule")
        missing = [k for k in needed if not getattr(self, k)]
        if self.confirmatory and missing:
            raise ValueError(f"a confirmatory job needs {missing}")
        if self.confirmatory and self.explore:
            raise ValueError("an explore job is never confirmatory: set confirmatory: false or drop explore: true")
        return self


def load_spec(path: str | Path) -> JobSpec:
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping of job spec fields")
    if "smoke" in raw:
        raise ValueError(f"{path}: 'smoke' is set by the runner (--smoke), not in the spec")
    return JobSpec(**raw)


def get_logger(name: str = "curveline") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def seed_everything(seed: int) -> None:
    """Backstop for library code using global RNGs; our own code takes explicit seeds."""
    import torch

    random.seed(seed)
    np.random.seed(seed)  # third-party code uses the global RNG
    torch.manual_seed(seed)


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)


def git_state(root: Path) -> dict[str, Any]:
    """HEAD sha and whether the tree differs from it (untracked files included; UNTRACKED_OUTPUTS ignored)."""
    excludes = [f":(exclude){d}" for d in UNTRACKED_OUTPUTS]
    status = _git(root, "status", "--porcelain", "--", ".", *excludes).stdout.strip()
    return {"sha": _git(root, "rev-parse", "HEAD").stdout.strip(), "dirty": bool(status), "status": status}


PROPOSED = "PROPOSED"  # marks a spec value (or its comment) Zach has not approved yet; upper case only


def proposed_keys(text: str) -> list[str]:
    """Where a spec's YAML text still says PROPOSED: "<dotted key> (line n)" per marked line, the key being the
    innermost one whose entry spans that line (a comment on a value's line or inside its block counts; a flow mapping
    names its parent; text outside every key is "(top level)")."""
    marked = [i for i, line in enumerate(text.splitlines()) if PROPOSED in line]
    if not marked:
        return []
    root = yaml.compose(text)
    return [f"{_key_at(root, i, '') or '(top level)'} (line {i + 1})" for i in marked]


def _key_at(node: Any, line: int, path: str) -> str:
    if isinstance(node, yaml.MappingNode):
        kids = [(f"{path}.{k.value}" if path else str(k.value), k.start_mark.line, v) for k, v in node.value]
    elif isinstance(node, yaml.SequenceNode):
        kids = [(f"{path}[{j}]", v.start_mark.line, v) for j, v in enumerate(node.value)]
    else:
        return path
    if sum(start == line for _, start, _ in kids) > 1:  # several entries on this line (flow style): their parent
        return path
    for j, (key, start, value) in enumerate(kids):
        end = kids[j + 1][1] - 1 if j + 1 < len(kids) else value.end_mark.line - (value.end_mark.column == 0)
        if start <= line <= max(start, end):
            return _key_at(value, line, key)
    return path


def check_proposed(spec_path: Path, spec: JobSpec) -> None:
    """Refuse a confirmatory spec whose file still says PROPOSED (proposed_keys), naming the file and the keys."""
    if not spec.confirmatory:
        return
    keys = proposed_keys(Path(spec_path).read_text())
    if keys:
        raise SystemExit(
            f"{spec_path} is confirmatory but still has PROPOSED values: {'; '.join(keys)}. Approve or change each, "
            f"drop its PROPOSED marker and commit, then run it (--smoke runs it as is)."
        )


def proposed_warning(spec_path: Path, spec: JobSpec) -> str | None:
    """The WARNING for a non-confirmatory spec (a gate, harvest, pick, pilot or explore run) whose file still says
    PROPOSED (proposed_keys): it runs anyway, never refused; None when there is nothing to say."""
    if spec.confirmatory:
        return None
    keys = proposed_keys(Path(spec_path).read_text())
    if not keys:
        return None
    return (f"WARNING: {spec_path} ({spec.id}, not confirmatory) runs with PROPOSED values: {'; '.join(keys)}. "
            f"Its results rest on values not yet approved.")  # fmt: skip


def check_committed(spec_path: Path, root: Path) -> None:
    """Refuse a dirty tree or a spec file git does not track (a real run must be reproducible from its sha)."""
    state = git_state(root)
    if not state["sha"]:
        raise SystemExit(f"{root} is not a git repository with a commit")
    if _git(root, "ls-files", "--error-unmatch", str(spec_path.resolve())).returncode != 0:
        raise SystemExit(f"{spec_path} is not committed: commit the job spec before running it (or use --smoke)")
    if state["dirty"]:
        raise SystemExit(f"the git tree is dirty; commit or stash first (or use --smoke):\n{state['status']}")


def save_tree_state(root: Path, run_dir: Path, state: dict[str, Any]) -> None:
    """For a run from a dirty tree: git status, and a patch of the tracked changes against HEAD plus every untracked
    source file (SNAPSHOT_DIRS, under SNAPSHOT_MAX_BYTES), so `git apply` on the recorded sha rebuilds the tree."""
    io.atomic_write_text(run_dir / "git_status.txt", state["status"] + "\n")
    excludes = [f":(exclude){d}" for d in UNTRACKED_OUTPUTS]
    parts = [_git(root, "diff", "--binary", "HEAD", "--", ".", *excludes).stdout]
    untracked = _git(root, "ls-files", "--others", "--exclude-standard", "--", *SNAPSHOT_DIRS).stdout.split()
    for rel in untracked:
        if (root / rel).is_file() and (root / rel).stat().st_size <= SNAPSHOT_MAX_BYTES:
            parts.append(_git(root, "diff", "--binary", "--no-index", "--", "/dev/null", rel).stdout)
    io.atomic_write_text(run_dir / "git_diff.patch", "".join(parts))


def package_versions() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    import torch

    out["torch_cuda"] = torch.version.cuda
    card = gpu.query() if torch.cuda.is_available() else None  # nvidia-smi: no CUDA context in this process
    out["gpu"] = card.name if card is not None else None
    return out


def run_base(spec: JobSpec, root: Path) -> Path:
    """Where a spec's runs go: cache/smoke/ (--smoke), runs/explore/ (explore: true) or results/."""
    return root / ("cache/smoke" if spec.smoke else "runs/explore" if spec.explore else "results")


def load_main(exp: str, root: Path) -> Callable[[JobSpec, Path], Any]:
    """scripts/<exp>.py's main(spec, run_dir), imported by path (scripts/ is not a package)."""
    path = root / "scripts" / f"{exp}.py"
    if not path.exists():
        raise SystemExit(f"no experiment script {path}")
    spec = importlib.util.spec_from_file_location(exp, path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "main", None)):
        raise SystemExit(f"{path} has no main(spec, run_dir)")
    return module.main


def start_run(spec: JobSpec, spec_path: Path, root: Path) -> Path:
    """Create the run dir (never an existing one) and write manifest.json into it."""
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = run_base(spec, root) / spec.exp / f"{stamp}_{spec.id}"
    run_dir.mkdir(parents=True, exist_ok=False)  # runs are written once
    model = pinned(spec.model)
    state = git_state(root)
    if state["dirty"] and (spec.explore or spec.smoke):
        save_tree_state(root, run_dir, state)
    io.write_json(
        run_dir / "manifest.json",
        {
            "id": spec.id,
            "exp": spec.exp,
            "smoke": spec.smoke,
            "explore": spec.explore,
            "gpu_gb": spec.gpu_gb,
            "spec": spec.model_dump(mode="json"),
            "spec_path": str(spec_path),
            "spec_sha256": io.sha256(spec_path),
            "git": {k: v for k, v in state.items() if k != "status"},
            "model": {"key": model.key, "repo": model.repo, "revision": model.revision, "dtype": model.dtype},
            "packages": package_versions(),
            "host": platform.node(),
            "python": sys.version.split()[0],
            "argv": sys.argv,
            "started": dt.datetime.now().isoformat(timespec="seconds"),
        },
    )
    return run_dir


def run(spec_path: str | Path, *, smoke: bool = False, root: Path | None = None) -> Path:
    """Check, start, run and close one job; returns its run dir. An error in main is recorded in done.json and
    re-raised."""
    root = Path.cwd() if root is None else root
    os.environ.update(gpu.alloc_env(dict(os.environ)))  # before CUDA initialises (gpu.alloc_env)
    spec_path = Path(spec_path)
    spec = load_spec(spec_path)
    if smoke:
        spec = spec.model_copy(update={"smoke": True})
    elif not spec.explore:
        check_proposed(spec_path, spec)
        check_committed(spec_path, root)
    warning = proposed_warning(spec_path, spec)
    if warning:
        print(warning, file=sys.stderr, flush=True)
    main = load_main(spec.exp, root)
    run_dir = start_run(spec, spec_path, root)
    log = get_logger(spec.exp)
    log.info(f"run dir: {run_dir}")
    budget_before = os.environ.get(gpu.ENV_GPU_GB)
    use_gpu_budget(spec, log)
    seed_everything(spec.seeds[0])
    wb = wandb_start(spec, run_dir, log)
    t0, status, error = time.time(), "ok", None
    try:
        main(spec, run_dir)
    except BaseException as e:
        status, error = "error", "".join(traceback.format_exception(e))
        raise
    finally:
        if budget_before is None:  # one job per process on the box; tests run several
            os.environ.pop(gpu.ENV_GPU_GB, None)
        else:
            os.environ[gpu.ENV_GPU_GB] = budget_before
        io.write_json(
            run_dir / "done.json",
            {
                "ended": dt.datetime.now().isoformat(timespec="seconds"),
                "seconds": round(time.time() - t0, 1),
                "status": status,
                "error": error,
                "gpu_peak_gb": gpu_peak_gb(),
            },
        )
        log.info(f"{status} in {time.time() - t0:.0f}s -> {run_dir}")
        if (run_dir / "LOCAL_ONLY.txt").exists():  # its numbers dir gets the run's record too (box.sh predestroy)
            try:
                export_numbers(run_dir, ("manifest.json", "done.json"))
            except OSError as e:
                log.warning(f"could not copy manifest / done into {numbers_dir(run_dir)}: {e}")
        wandb_finish(wb, run_dir, status, log)
    return run_dir


LOCAL_ONLY_TASKS = ("refusal",)  # tasks whose completions (to borderline / toxic requests) never leave the box
LOCAL_ONLY_NOTE = ("LOCAL ONLY: this run dir holds model completions to borderline and toxic requests. Read them on "
                   "the box; never copy them off it, publish them or commit them (scripts/box.sh pull skips this "
                   "directory).")  # fmt: skip


def mark_local_only(run_dir: Path, task: str, *, force: bool = False) -> bool:
    """Write LOCAL_ONLY.txt into run_dir when `task`'s completions must stay on the box (or `force`); returns whether
    it did. Call it before the first completion is written, so a pull never sees one without the marker."""
    if not force and task not in LOCAL_ONLY_TASKS:
        return False
    io.atomic_write_text(Path(run_dir) / "LOCAL_ONLY.txt", LOCAL_ONLY_NOTE + "\n")
    return True


# A LOCAL_ONLY run dir never leaves the box, so its numbers would go with the box. Its completion-free numbers (per-row
# ids, labels, scores and readouts; summaries and tables) are written beside it, in <run dir>.numbers/, which
# scripts/box.sh pull copies. Scripts write their per-row files with write_numbers (checked by no_text) and copy their
# completion-free files with export_numbers; run() copies manifest.json and done.json.
NUMBERS_SUFFIX = ".numbers"
LABEL_MAX = 80  # the longest string a numbers row may hold: an id, a label or a category name, never text


def numbers_dir(run_dir: Path) -> Path:
    """<run dir>.numbers/: the pullable sibling of a LOCAL_ONLY run dir."""
    run_dir = Path(run_dir)
    return run_dir.with_name(run_dir.name + NUMBERS_SUFFIX)


def no_text(obj: Any, where: str = "") -> None:
    """Raise ValueError unless every leaf of obj is a number, a bool, None or a one-line string of at most LABEL_MAX
    characters (an id or a label). A backstop: the writers pick their fields so that no prompt or completion is one
    of them; a short completion would pass this check, a prompt or a long one would not."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            no_text(v, f"{where}.{k}" if where else str(k))
    elif isinstance(obj, list | tuple):
        for j, v in enumerate(obj):
            no_text(v, f"{where}[{j}]")
    elif isinstance(obj, str):
        if len(obj) > LABEL_MAX or "\n" in obj:
            raise ValueError(f"{where or 'a value'}: {len(obj)} characters of text; a numbers file holds no text")
    elif not (obj is None or isinstance(obj, bool | int | float | np.integer | np.floating | np.bool_)):
        raise ValueError(f"{where or 'a value'}: a {type(obj).__name__}; a numbers file holds numbers and labels")


def write_numbers(run_dir: Path, name: str, data: Any) -> Path:
    """Write `data` into numbers_dir(run_dir)/name: a .jsonl name takes per-row dicts (ids, labels, scores, readouts),
    each checked by no_text; a .json name takes one document the caller has already stripped of every completion."""
    if not name.endswith((".json", ".jsonl")):
        raise ValueError(f"a numbers file is .json or .jsonl, got {name!r}")
    rows = list(data) if name.endswith(".jsonl") else None
    for i, row in enumerate(rows or []):  # checked before anything is written
        no_text(row, f"{name}[{i}]")
    path = numbers_dir(run_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return io.write_jsonl(path, rows) if rows is not None else io.write_json(path, data)


def export_numbers(run_dir: Path, names: Sequence[str]) -> list[Path]:
    """Copy the files of `names` that exist in run_dir (completion-free ones only: summaries, per-item rates, tables,
    npz arrays) into numbers_dir(run_dir); returns the copies."""
    out = []
    for name in names:
        src = Path(run_dir) / name
        if src.is_file():
            dst = numbers_dir(run_dir) / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            out.append(io.atomic_write_bytes(dst, src.read_bytes()))
    return out


WANDB_PROJECT = "curve-or-line"


def wandb_start(spec: JobSpec, run_dir: Path, log: logging.Logger) -> Any:
    """A W&B run mirroring this one (None for smoke runs, without WANDB_API_KEY, or when W&B fails: warned)."""
    if spec.smoke or not os.environ.get("WANDB_API_KEY"):
        return None
    try:
        import wandb  # lazy: only runs that log pay the import

        manifest = io.read_json(run_dir / "manifest.json")
        config = {k: manifest[k] for k in ("spec", "git", "model", "spec_sha256", "explore", "gpu_gb")}
        return wandb.init(
            project=WANDB_PROJECT,
            name=run_dir.name,
            group=spec.exp,
            job_type="explore" if spec.explore else "results",
            config={**config, "seeds": list(spec.seeds), "run_dir": str(run_dir)},
            dir=str(run_dir),  # wandb/ inside the run dir
            settings=wandb.Settings(console="off"),  # stdout stays on the box (refusal completions are local only)
        )
    except Exception as e:  # W&B must never fail a run
        log.warning(f"W&B: init failed, the run goes on without it ({type(e).__name__}: {e})")
        return None


def scalar_leaves(obj: Any, prefix: str = "") -> dict[str, Any]:
    """{"a/b/c": value} for every number, bool or string in nested dicts (lists are skipped)."""
    if isinstance(obj, dict):
        return {k: v for key, val in obj.items() for k, v in scalar_leaves(val, f"{prefix}{key}/").items()}
    if isinstance(obj, bool | int | float | str):
        return {prefix.rstrip("/"): obj}
    return {}


def wandb_finish(wb: Any, run_dir: Path, status: str, log: logging.Logger) -> None:
    """Log done.json and summary.json's scalar leaves to the W&B run and finish it with the job's exit status."""
    if wb is None:
        return
    try:
        leaves = scalar_leaves({"done": io.read_json(run_dir / "done.json")})
        if (run_dir / "summary.json").exists():
            leaves |= scalar_leaves({"summary": io.read_json(run_dir / "summary.json")})
        numbers = {k: v for k, v in leaves.items() if isinstance(v, int | float) and not isinstance(v, bool)}
        if numbers:
            wb.log(numbers)
        wb.summary.update({k: v for k, v in leaves.items() if k not in numbers})
    except Exception as e:
        log.warning(f"W&B: logging the results failed ({type(e).__name__}: {e})")
    try:
        wb.finish(exit_code=0 if status == "ok" else 1)
    except Exception as e:
        log.warning(f"W&B: finish failed ({type(e).__name__}: {e})")


def use_gpu_budget(spec: JobSpec, log: logging.Logger) -> None:
    """Export spec.gpu_gb for sample.run_vllm and, under the lanes runner (gpu.ENV_ENFORCE=1), cap the torch allocator
    at it, so a job past its declaration fails alone instead of starving a neighbour."""
    if spec.gpu_gb is None:
        os.environ.pop(gpu.ENV_GPU_GB, None)
        return
    os.environ[gpu.ENV_GPU_GB] = str(spec.gpu_gb)
    if os.environ.get(gpu.ENV_ENFORCE) == "1" and spec.gpu_gb > 0:
        fraction = gpu.cap_torch_memory(spec.gpu_gb)
        if fraction is None:
            log.warning("torch has no lazy CUDA hook: gpu_gb is not enforced for this job")
        else:
            log.info(f"torch allocator capped at {fraction:.3f} of the card (gpu_gb {spec.gpu_gb})")


def gpu_peak_gb() -> float | None:
    """The torch allocator's peak reserved memory (GiB) in this process, or None if it never used CUDA."""
    import torch

    if not torch.cuda.is_initialized():
        return None
    return round(torch.cuda.max_memory_reserved() / 2**30 + gpu.CONTEXT_GB, 2)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m curveline.run", description="Run one job spec (committed unless explore: true)."
    )
    parser.add_argument("spec", type=Path, help="jobs/<exp>/<id>.yaml")
    parser.add_argument("--smoke", action="store_true", help="quick run: no git checks, spec.smoke=True, cache/smoke/")
    args = parser.parse_args(argv)
    run(args.spec, smoke=args.smoke)


if __name__ == "__main__":
    main()
