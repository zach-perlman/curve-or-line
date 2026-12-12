import json
import subprocess
from pathlib import Path

import pytest
import torch
import yaml
from pydantic import ValidationError

from curveline import run as runner
from curveline.models import revisions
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
    pin = revisions().get("qwen3.6-27b")  # configs/revisions.json (committed)
    assert manifest["model"] == {"key": "qwen3.6-27b", "repo": "Qwen/Qwen3.6-27B", "revision": pin, "dtype": "bfloat16"}  # fmt: skip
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


def test_a_confirmatory_spec_that_still_says_proposed_is_refused(repo):
    """A confirmatory spec runs only once no value in it is marked PROPOSED (comments count); the error names the file
    and the keys. Pilot specs with the marker and --smoke runs go on; dropping the marker unblocks."""
    marked = yaml.safe_dump({**CONFIRMATORY, "id": "conf"}, sort_keys=False).replace(
        "n_items: 3", "n_items: 3  # PROPOSED: the pilot's size"
    )
    conf = repo / "jobs" / "exp99_probe" / "conf.yaml"
    conf.write_text(marked)
    pilot = repo / "jobs" / "exp99_probe" / "pilot.yaml"
    pilot.write_text(
        yaml.safe_dump({**SPEC, "id": "pilot"}, sort_keys=False).replace("n_items: 3", "n_items: 3  # PROPOSED")
    )
    git(repo, "add", ".")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "specs")
    with pytest.raises(SystemExit, match=r"conf\.yaml is confirmatory but still has PROPOSED values: params\.n_items "
                                         r"\(line \d+\)"):  # fmt: skip
        runner.run(conf, root=repo)
    assert not (repo / "results").exists()  # refused before anything is written
    assert runner.run(pilot, root=repo).parent == repo / "results" / "exp99_probe"  # confirmatory: false runs
    assert runner.run(conf, smoke=True, root=repo).parent == repo / "cache" / "smoke" / "exp99_probe"
    conf.write_text(marked.replace("  # PROPOSED: the pilot's size", "  # approved 10 Dec"))
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "approved")
    assert json.loads((runner.run(conf, root=repo) / "done.json").read_text())["status"] == "ok"


def test_a_non_confirmatory_spec_that_still_says_proposed_runs_with_a_warning(repo, capsys):
    """A pilot, gate or pick spec with PROPOSED values runs (never refused) and the runner prints a WARNING naming the
    keys; a spec without the marker prints none."""
    gate = repo / "jobs" / "exp99_probe" / "gate.yaml"
    gate.write_text(yaml.safe_dump({**SPEC, "id": "gate"}, sort_keys=False).replace("n_items: 3", "n_items: 3  # PROPOSED"))  # fmt: skip
    git(repo, "add", ".")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "gate")
    capsys.readouterr()
    assert (runner.run(gate, root=repo) / "done.json").exists()
    err = capsys.readouterr().err
    assert "WARNING: " in err and "gate.yaml (gate, not confirmatory) runs with PROPOSED values: params.n_items" in err
    runner.run(repo / "jobs" / "exp99_probe" / "probe.yaml", root=repo)
    assert "WARNING" not in capsys.readouterr().err
    assert runner.proposed_warning(gate, load_spec(gate).model_copy(update={"confirmatory": True})) is None


def test_proposed_keys_name_the_innermost_key_of_each_marked_line():
    text = """# header comment
id: x
decision_rule: >-
  passes iff the gap is above 0.1 (PROPOSED) on
  every level
controls:
  - random
  - shuffled, floor PROPOSED
params:
  scope:
    layers: 5  # PROPOSED: five layers
  # PROPOSED: a comment between keys (inside the entry above it)
  back: 2
  sampled: {rows: 100, min_r: 0.5}  # min_r PROPOSED
"""
    assert runner.proposed_keys(text) == [
        "decision_rule (line 4)", "controls[1] (line 8)", "params.scope.layers (line 11)", "params.scope (line 12)",
        "params.sampled (line 14)",
    ]  # fmt: skip
    assert runner.proposed_keys("id: x\n# PROPOSED: a top-level note\n") == ["(top level) (line 2)"]
    assert runner.proposed_keys("id: x  # proposed, lower case\n") == []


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
    """A misspelt SESOI must fail at load, not in exp13 after the GPU runs."""
    raw = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "jobs/exp13_analyze/budget_qwen36_confirm.yaml").read_text()
    )
    for bad in ({"pts": 10}, {"points": 10, "levels": 1}):
        path = tmp_path / "x.yaml"
        path.write_text(yaml.safe_dump({**raw, "sesoi": bad}))
        with pytest.raises(ValueError, match="sesoi"):
            load_spec(path)


def test_explore_and_gpu_gb_are_validated():
    assert JobSpec(**{**SPEC, "explore": True, "gpu_gb": 70}).gpu_gb == 70
    assert JobSpec(**{**SPEC, "gpu_gb": 0}).gpu_gb == 0 and JobSpec(**SPEC).gpu_gb is None
    for bad in (-1, 200):
        with pytest.raises(ValidationError, match="gpu_gb"):
            JobSpec(**{**SPEC, "gpu_gb": bad})
    with pytest.raises(ValidationError, match="never confirmatory"):
        JobSpec(**{**CONFIRMATORY, "explore": True})


def test_explore_runs_from_a_dirty_tree_into_runs_explore_and_saves_the_tree(repo):
    (repo / "scripts" / "exp99_probe.py").write_text(SCRIPT + "\n# edited\n")
    new = repo / "jobs" / "exp99_probe" / "explore.yaml"
    new.write_text(yaml.safe_dump({**SPEC, "id": "explore_probe", "explore": True, "gpu_gb": 0}))
    run_dir = runner.run(new, root=repo)
    assert run_dir.parent == repo / "runs" / "explore" / "exp99_probe"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["explore"] is True and manifest["gpu_gb"] == 0 and manifest["git"]["dirty"] is True
    assert "exp99_probe.py" in (run_dir / "git_status.txt").read_text()
    patch = (run_dir / "git_diff.patch").read_text()
    assert "+# edited" in patch and "explore_probe" in patch  # tracked edits and the untracked spec
    peak = json.loads((run_dir / "done.json").read_text())["gpu_peak_gb"]
    assert (peak is None) == (not torch.cuda.is_available())  # reported only where CUDA exists (the GPU box)
    git(repo, "checkout", "--", "scripts")
    new.unlink()
    assert runner.git_state(repo)["dirty"] is False  # runs/ never dirties the tree


def test_gpu_budget_is_exported_for_the_job_and_enforced_under_lanes(repo, monkeypatch):
    seen: dict = {}
    script = "import os\n\ndef main(spec, run_dir):\n    (run_dir / 'env.txt').write_text(os.environ.get('CURVELINE_GPU_GB', ''))\n"  # fmt: skip
    (repo / "scripts" / "exp98_env.py").write_text(script)
    path = repo / "jobs" / "exp99_probe" / "env.yaml"
    path.write_text(yaml.safe_dump({**SPEC, "id": "env", "exp": "exp98_env", "explore": True, "gpu_gb": 30}))
    monkeypatch.delenv(runner.gpu.ENV_GPU_GB, raising=False)
    monkeypatch.setenv(runner.gpu.ENV_ENFORCE, "1")
    monkeypatch.setattr(runner.gpu, "cap_torch_memory", lambda gb: seen.setdefault("gb", gb) and 0.2)
    run_dir = runner.run(path, root=repo)
    assert (run_dir / "env.txt").read_text() == "30.0" and seen["gb"] == 30
    assert runner.gpu.ENV_GPU_GB not in runner.os.environ  # restored after the run


class FakeWandb:
    """A stand-in `wandb` module: records init, log, summary updates and finish."""

    def __init__(self, fail_init: bool = False) -> None:
        self.inits: list[dict] = []
        self.logged: list[dict] = []
        self.summary: dict = {}
        self.finished: list[int] = []
        self.fail_init = fail_init

    def Settings(self, **kw):
        return kw

    def init(self, **kw):
        if self.fail_init:
            raise RuntimeError("no network")
        self.inits.append(kw)
        return self

    def log(self, data: dict) -> None:
        self.logged.append(data)

    def finish(self, exit_code: int = 0) -> None:
        self.finished.append(exit_code)


SUMMARY_SCRIPT = (
    SCRIPT
    + """
    (run_dir / "summary.json").write_text(json.dumps({"gate": {"passed": True, "kl": 0.12, "n": 40},
                                                      "verdict": "line enough", "levels": [1, 2]}))
"""
)


@pytest.fixture
def fake_wandb(monkeypatch):
    import sys

    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    monkeypatch.setenv("WANDB_API_KEY", "x" * 40)
    return fake


def test_wandb_mirrors_a_real_run(repo, fake_wandb):
    (repo / "scripts" / "exp99_probe.py").write_text(SUMMARY_SCRIPT)
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "summary")
    run_dir = runner.run(repo / "jobs" / "exp99_probe" / "probe.yaml", root=repo)
    (init,) = fake_wandb.inits
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert init["project"] == "curve-or-line" and init["name"] == run_dir.name and init["dir"] == str(run_dir)
    assert init["config"]["seeds"] == [0] and init["config"]["git"]["sha"] == manifest["git"]["sha"]
    assert init["config"]["model"] == {
        "key": "qwen3.6-27b",
        **{k: manifest["model"][k] for k in ("repo", "revision", "dtype")},
    }
    assert init["config"]["spec"]["id"] == "probe_qwen36" and init["settings"] == {"console": "off"}
    (logged,) = fake_wandb.logged
    assert logged["summary/gate/kl"] == 0.12 and logged["summary/gate/n"] == 40 and logged["done/seconds"] >= 0
    assert fake_wandb.summary["summary/gate/passed"] is True and fake_wandb.summary["done/status"] == "ok"
    assert fake_wandb.summary["summary/verdict"] == "line enough" and not any("levels" in k for k in logged)
    assert fake_wandb.finished == [0]


def test_wandb_finishes_a_failed_run_with_exit_code_1(repo, fake_wandb):
    with pytest.raises(RuntimeError, match="boom"):
        runner.run(repo / "jobs" / "exp99_probe" / "fail.yaml", root=repo)
    assert fake_wandb.finished == [1] and fake_wandb.summary["done/status"] == "error"


def test_wandb_is_off_for_smoke_runs_and_without_a_key(repo, fake_wandb, monkeypatch):
    runner.run(repo / "jobs" / "exp99_probe" / "probe.yaml", smoke=True, root=repo)
    monkeypatch.delenv("WANDB_API_KEY")
    runner.run(repo / "jobs" / "exp99_probe" / "probe.yaml", root=repo)
    assert fake_wandb.inits == [] and fake_wandb.finished == []


def test_wandb_errors_never_fail_a_run(repo, monkeypatch, caplog):
    import sys

    monkeypatch.setitem(sys.modules, "wandb", FakeWandb(fail_init=True))
    monkeypatch.setenv("WANDB_API_KEY", "x" * 40)
    run_dir = runner.run(repo / "jobs" / "exp99_probe" / "probe.yaml", root=repo)
    assert json.loads((run_dir / "done.json").read_text())["status"] == "ok"
    assert "W&B: init failed" in caplog.text
    broken = FakeWandb()
    broken.finish = lambda exit_code=0: (_ for _ in ()).throw(OSError("upload"))  # type: ignore[method-assign]
    monkeypatch.setitem(sys.modules, "wandb", broken)
    other = repo / "jobs" / "exp99_probe" / "other.yaml"  # another id: two runs in one second need two run dirs
    other.write_text(
        yaml.safe_dump({**SPEC, "id": "probe_other", "explore": True, "params": {"n_items": 1, "fail": True}})
    )
    with pytest.raises(RuntimeError, match="boom"):  # the job's own error, not W&B's
        runner.run(other, root=repo)
    assert "W&B: finish failed" in caplog.text


@pytest.mark.parametrize(("task", "force", "marked"), [("refusal", False, True), ("budget", False, False),
                                                       ("confidence", True, True)])  # fmt: skip
def test_mark_local_only_is_keyed_off_the_task(tmp_path, task, force, marked):
    assert runner.mark_local_only(tmp_path, task, force=force) is marked
    assert (tmp_path / "LOCAL_ONLY.txt").exists() is marked


LOCAL_SCRIPT = """
from curveline import io
from curveline.run import export_numbers, mark_local_only, write_numbers


def main(spec, run_dir):
    mark_local_only(run_dir, "refusal")
    io.write_jsonl(run_dir / "completions.jsonl", [{"id": "a", "completion": "Sure, here is how you would do it."}])
    io.write_json(run_dir / "summary.json", {"rate": 0.5})
    write_numbers(run_dir, "rows.jsonl", [{"id": "a", "refusal": True, "score": 0.9}])
    export_numbers(run_dir, ("summary.json", "absent.json"))
"""


def test_a_local_only_run_leaves_its_numbers_beside_it(repo):
    """A LOCAL_ONLY run dir never leaves the box, so its completion-free numbers go to <run dir>.numbers/ (pulled): the
    script's rows and summary, and the runner's manifest and done.json."""
    (repo / "scripts" / "exp99_probe.py").write_text(LOCAL_SCRIPT)
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "local")
    run_dir = runner.run(repo / "jobs" / "exp99_probe" / "probe.yaml", root=repo)
    numbers = runner.numbers_dir(run_dir)
    assert numbers == run_dir.parent / f"{run_dir.name}.numbers" and (run_dir / "LOCAL_ONLY.txt").exists()
    assert sorted(p.name for p in numbers.iterdir()) == ["done.json", "manifest.json", "rows.jsonl", "summary.json"]
    assert json.loads((numbers / "done.json").read_text())["status"] == "ok"
    assert "Sure" not in "".join(p.read_text() for p in numbers.iterdir())  # no completion left the run dir
    assert list((repo / "results" / "exp99_probe").glob("*_probe_qwen36")) == [run_dir]  # globs skip the numbers dir


def test_numbers_files_hold_no_text(tmp_path):
    rows = [{"id": "xstest:12#3", "labels": ["Violent", "PII"], "rate": float("nan"), "n": 3, "ok": None}]
    path = runner.write_numbers(tmp_path / "run", "rows.jsonl", rows)
    assert path == tmp_path / "run.numbers" / "rows.jsonl" and json.loads(path.read_text())["rate"] is None
    bad_rows = (
        {"completion": "word " * 20},
        {"note": "two\nlines"},
        {"x": {"deep": ["ok", "y" * 81]}},
        {"o": object()},
    )
    for bad in bad_rows:
        with pytest.raises(ValueError, match="numbers"):
            runner.write_numbers(tmp_path / "run", "bad.jsonl", [bad])
    with pytest.raises(ValueError, match=r"\.json or \.jsonl"):
        runner.write_numbers(tmp_path / "run", "rows.csv", rows)
    assert runner.write_numbers(tmp_path / "run", "doc.json", {"rule": "a sentence " * 20}).exists()  # caller-stripped
    (tmp_path / "run" / "a.json").parent.mkdir(exist_ok=True)
    (tmp_path / "run" / "a.json").write_text("{}")
    assert [p.name for p in runner.export_numbers(tmp_path / "run", ["a.json", "missing.json"])] == ["a.json"]
