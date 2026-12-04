import json
import subprocess
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from curveline import run as runner
from curveline.run import JobSpec, load_spec

SPEC = {
    "id": "probe_qwen36",
    "exp": "exp99_probe",
    "model": "qwen3.6-27b",
    "question": "Does the runner write the manifest first?",
    "why_it_matters": "Runs are written once and described before they start.",
    "params": {"n_items": 3},
}
CONFIRMATORY = {
    **SPEC,
    "confirmatory": True,
    "hypotheses": {"H1": {"prediction": "line within 10 points of curve", "numbers": {"sesoi": 10}, "prior": 0.6}},
    "decision_rule": "TOST at SESOI",
    "controls": ["random direction"],
    "n": {"items": 200},
    "sesoi": {"points": 10},
    "kl_budgets": [0.1, 0.3],
    "layer_rule": "earliest layer within 90% of the max",
    "deviations": [{"date": "2026-12-03", "note": "n raised after the pilot"}],
}
SCRIPT = """
import json


def main(spec, run_dir):
    manifest = json.loads((run_dir / "manifest.json").read_text())
    (run_dir / "seen.json").write_text(json.dumps({"manifest_id": manifest["id"], "smoke": spec.smoke,
                                                   "n_items": spec.params["n_items"]}))
    if spec.params.get("fail"):
        raise RuntimeError("boom")
"""


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "scripts").mkdir()
    (tmp_path / ".gitignore").write_text("__pycache__/\n")  # as the repo's own
    (tmp_path / "scripts" / "exp99_probe.py").write_text(SCRIPT)
    (tmp_path / "jobs" / "exp99_probe").mkdir(parents=True)
    (tmp_path / "jobs" / "exp99_probe" / "probe.yaml").write_text(yaml.safe_dump(SPEC))
    (tmp_path / "jobs" / "exp99_probe" / "fail.yaml").write_text(yaml.safe_dump({**SPEC, "params": {"n_items": 1, "fail": True}}))  # fmt: skip
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    return tmp_path


def test_spec_validation(tmp_path):
    assert JobSpec(**SPEC).seeds == [0]
    assert JobSpec(**CONFIRMATORY).deviations[0].note.startswith("n raised")
    for bad in ({"modle": "x"}, {"model": "gpt-2"}, {"exp": "budget"}, {"id": "a b"}, {"seeds": []}):
        with pytest.raises(ValidationError):
            JobSpec(**{**SPEC, **bad})
    with pytest.raises(ValidationError, match="confirmatory job needs"):
        JobSpec(**{**CONFIRMATORY, "controls": [], "kl_budgets": []})
    with pytest.raises(ValidationError):
        JobSpec(**{**CONFIRMATORY, "deviations": [{"note": "undated"}]})
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump({**SPEC, "smoke": True}))
    with pytest.raises(ValueError, match="set by the runner"):
        load_spec(path)


def test_run_writes_manifest_before_main_and_done_after(repo):
    spec_path = repo / "jobs" / "exp99_probe" / "probe.yaml"
    run_dir = runner.run(spec_path, root=repo)
    assert run_dir.parent == repo / "results" / "exp99_probe" and run_dir.name.endswith("_probe_qwen36")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert json.loads((run_dir / "seen.json").read_text()) == {"manifest_id": "probe_qwen36", "smoke": False, "n_items": 3}  # fmt: skip
    assert manifest["git"]["dirty"] is False and len(manifest["git"]["sha"]) == 40
    assert manifest["spec"]["params"] == {"n_items": 3} and len(manifest["spec_sha256"]) == 64
    assert manifest["model"] == {"key": "qwen3.6-27b", "repo": "Qwen/Qwen3.6-27B", "revision": None, "dtype": "bfloat16"}  # fmt: skip
    assert "torch" in manifest["packages"] and manifest["started"]
    done = json.loads((run_dir / "done.json").read_text())
    assert done["status"] == "ok" and done["error"] is None
    # the run's own output (results/) does not make the next run's tree dirty
    assert runner.git_state(repo)["dirty"] is False


def test_errors_are_recorded_and_raised(repo):
    with pytest.raises(RuntimeError, match="boom"):
        runner.run(repo / "jobs" / "exp99_probe" / "fail.yaml", root=repo)
    (run_dir,) = (repo / "results" / "exp99_probe").iterdir()
    done = json.loads((run_dir / "done.json").read_text())
    assert done["status"] == "error" and "boom" in done["error"]


def test_dirty_tree_and_uncommitted_spec_are_refused(repo):
    spec_path = repo / "jobs" / "exp99_probe" / "probe.yaml"
    new = repo / "jobs" / "exp99_probe" / "new.yaml"
    new.write_text(yaml.safe_dump({**SPEC, "id": "new"}))
    with pytest.raises(SystemExit, match="not committed"):
        runner.run(new, root=repo)
    new.unlink()
    (repo / "scripts" / "exp99_probe.py").write_text(SCRIPT + "\n# edited\n")
    with pytest.raises(SystemExit, match="dirty"):
        runner.run(spec_path, root=repo)
    assert not (repo / "results").exists()  # nothing written before the checks pass


def test_smoke_skips_checks_and_writes_to_cache(repo):
    (repo / "scripts" / "exp99_probe.py").write_text(SCRIPT + "\n# edited\n")
    new = repo / "jobs" / "exp99_probe" / "new.yaml"
    new.write_text(yaml.safe_dump({**SPEC, "id": "new"}))
    run_dir = runner.run(new, smoke=True, root=repo)
    assert run_dir.parent == repo / "cache" / "smoke" / "exp99_probe"
    assert json.loads((run_dir / "seen.json").read_text())["smoke"] is True
    assert json.loads((run_dir / "manifest.json").read_text())["git"]["dirty"] is True


def test_run_dirs_are_never_overwritten(repo, monkeypatch):
    spec = load_spec(repo / "jobs" / "exp99_probe" / "probe.yaml")
    spec_path = repo / "jobs" / "exp99_probe" / "probe.yaml"

    class FrozenClock(runner.dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 3, 12, 0, 0)

    monkeypatch.setattr(runner.dt, "datetime", FrozenClock)
    first = runner.start_run(spec, spec_path, repo)
    assert first.name == "20261203-120000_probe_qwen36"
    with pytest.raises(FileExistsError):
        runner.start_run(spec, spec_path, repo)


def test_missing_script_fails_before_any_run_dir(repo):
    path = repo / "jobs" / "exp99_probe" / "other.yaml"
    path.write_text(yaml.safe_dump({**SPEC, "exp": "exp98_missing"}))
    with pytest.raises(SystemExit, match="no experiment script"):
        runner.run(path, smoke=True, root=repo)
    assert not (repo / "cache").exists()


def test_cli(repo, monkeypatch):
    monkeypatch.chdir(repo)
    runner.main(["jobs/exp99_probe/probe.yaml", "--smoke"])
    (run_dir,) = (repo / "cache" / "smoke" / "exp99_probe").iterdir()
    assert (run_dir / "done.json").exists()


def test_sesoi_keys_are_checked_at_load(tmp_path):
    """Audit 4 Dec: a misspelt SESOI used to load and fail only in exp13, after the GPU runs."""
    raw = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "jobs/exp13_analyze/budget_qwen36_pilot.yaml").read_text()
    )
    for bad in ({"pts": 10}, {"points": 10, "levels": 1}):
        path = tmp_path / "x.yaml"
        path.write_text(yaml.safe_dump({**raw, "sesoi": bad}))
        with pytest.raises(ValueError, match="sesoi"):
            load_spec(path)
