"""Job runner: one committed YAML job spec in, one never-overwritten run directory out.

    uv run python -m curveline.run jobs/<exp>/<id>.yaml [--smoke]

Run dir: results/<exp>/<YYYYmmdd-HHMMSS>_<id>/ (smoke runs: cache/smoke/<exp>/...), created with exist_ok=False.
    manifest.json  written BEFORE the experiment starts: spec, spec sha256, git sha + dirty flag, model key + revision,
                   package versions, host, argv, start time
    done.json      written after it ends: end time, seconds, status ("ok" | "error") and the error
    ...            whatever scripts/<exp>.py:main(spec, run_dir) writes
A real run refuses a dirty tree (results/, cache/ and log/ aside) and a spec that is not committed; --smoke skips both
checks, sets spec.smoke (scripts shrink their n) and writes under cache/smoke/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import logging
import platform
import random
import re
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from curveline import io
from curveline.models import MODELS, pinned

UNTRACKED_OUTPUTS = ("results", "cache", "log")  # never make a tree dirty: earlier runs' outputs live here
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

    @model_validator(mode="after")
    def _confirmatory(self) -> JobSpec:
        needed = ("hypotheses", "decision_rule", "controls", "n", "sesoi", "kl_budgets", "layer_rule")
        missing = [k for k in needed if not getattr(self, k)]
        if self.confirmatory and missing:
            raise ValueError(f"a confirmatory job needs {missing}")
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
    """HEAD sha and whether the tree differs from it (untracked files included; results/, cache/, log/ ignored)."""
    excludes = [f":(exclude){d}" for d in UNTRACKED_OUTPUTS]
    status = _git(root, "status", "--porcelain", "--", ".", *excludes).stdout.strip()
    return {"sha": _git(root, "rev-parse", "HEAD").stdout.strip(), "dirty": bool(status), "status": status}


def check_committed(spec_path: Path, root: Path) -> None:
    """Refuse a dirty tree or a spec file git does not track (a real run must be reproducible from its sha)."""
    state = git_state(root)
    if not state["sha"]:
        raise SystemExit(f"{root} is not a git repository with a commit")
    if _git(root, "ls-files", "--error-unmatch", str(spec_path.resolve())).returncode != 0:
        raise SystemExit(f"{spec_path} is not committed: commit the job spec before running it (or use --smoke)")
    if state["dirty"]:
        raise SystemExit(f"the git tree is dirty; commit or stash first (or use --smoke):\n{state['status']}")


def package_versions() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    import torch

    out["torch_cuda"] = torch.version.cuda
    out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return out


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
    base = root / ("cache/smoke" if spec.smoke else "results") / spec.exp
    run_dir = base / f"{stamp}_{spec.id}"
    run_dir.mkdir(parents=True, exist_ok=False)  # runs are written once
    model = pinned(spec.model)
    io.write_json(
        run_dir / "manifest.json",
        {
            "id": spec.id,
            "exp": spec.exp,
            "smoke": spec.smoke,
            "spec": spec.model_dump(mode="json"),
            "spec_path": str(spec_path),
            "spec_sha256": io.sha256(spec_path),
            "git": {k: v for k, v in git_state(root).items() if k != "status"},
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
    spec_path = Path(spec_path)
    spec = load_spec(spec_path)
    if smoke:
        spec = spec.model_copy(update={"smoke": True})
    else:
        check_committed(spec_path, root)
    main = load_main(spec.exp, root)
    run_dir = start_run(spec, spec_path, root)
    log = get_logger(spec.exp)
    log.info(f"run dir: {run_dir}")
    seed_everything(spec.seeds[0])
    t0, status, error = time.time(), "ok", None
    try:
        main(spec, run_dir)
    except BaseException as e:
        status, error = "error", "".join(traceback.format_exception(e))
        raise
    finally:
        io.write_json(
            run_dir / "done.json",
            {
                "ended": dt.datetime.now().isoformat(timespec="seconds"),
                "seconds": round(time.time() - t0, 1),
                "status": status,
                "error": error,
            },
        )
        log.info(f"{status} in {time.time() - t0:.0f}s -> {run_dir}")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m curveline.run", description="Run one committed job spec.")
    parser.add_argument("spec", type=Path, help="jobs/<exp>/<id>.yaml")
    parser.add_argument("--smoke", action="store_true", help="quick run: no git checks, spec.smoke=True, cache/smoke/")
    args = parser.parse_args(argv)
    run(args.spec, smoke=args.smoke)


if __name__ == "__main__":
    main()
