"""curveline.lanes (plans, lanes, GPU admission, downloads, failures), curveline.gpu and vLLM's share of the card.

The scheduler runs against a fake world: a clock, fake processes with set durations and exit codes, and a fake
nvidia-smi whose used memory is the declared gpu_gb of the running jobs."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from curveline import gpu, io, lanes, sample
from curveline.lanes import Lanes, fits, load_plan, model_table, references, session_models

ROOT = Path(__file__).resolve().parents[1]
TABLE = """\
# key            disk  weights  sessions
qwen3.5-0.8b      1.7   1.7     s1
qwen3.8-27b      55.6  55.6     s1   # big
gemma-2-9b       37.0  18.5     s1
qwen3guard-gen-0.6b 1.5 1.5     s1
gemma-4-31b-it   62.5  62.5     other
"""


def spec(id: str, model: str, gpu_gb: float | None, exp: str = "exp00_sanity", **extra: Any) -> dict:
    d = {"id": id, "exp": exp, "model": model, "question": "q?", "why_it_matters": "w", **extra}
    return d if gpu_gb is None else {**d, "gpu_gb": gpu_gb}


SPECS = {
    "jobs/exp00_sanity/small.yaml": spec("sanity_small", "qwen3.5-0.8b", 4),
    "jobs/exp00_sanity/big.yaml": spec("sanity_big", "qwen3.8-27b", 62),
    "jobs/exp00_sanity/g2.yaml": spec("sanity_g2", "gemma-2-9b", 22),
    "jobs/explore/e1_budget.yaml": spec("e1_budget", "qwen3.8-27b", 70, "exp03_budget_gate", explore=True),
    "jobs/explore/e2_harvest.yaml": spec("e2_harvest", "qwen3.8-27b", 64, "exp10_harvest", explore=True),
    "jobs/explore/e2_probe.yaml": spec(
        "e2_probe", "qwen3.8-27b", 0, "exp11_geometry", explore=True,
        params={"harvest": "runs/explore/exp10_harvest/*_e2_harvest"},
    ),
}  # fmt: skip
JOBS = [
    "jobs/exp00_sanity/small.yaml",
    "jobs/exp00_sanity/big.yaml",
    "jobs/exp00_sanity/g2.yaml",
    "jobs/explore/e1_*.yaml",
    "jobs/explore/e2_*.yaml",
]


def write(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(obj if isinstance(obj, str) else yaml.safe_dump(obj))
    return path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    write(tmp_path / "configs" / "prefetch.txt", TABLE)
    for rel, d in SPECS.items():
        write(tmp_path / rel, d)
    return tmp_path


def make_plan(root: Path, jobs: list | None = None, **kw: Any) -> Path:
    return write(root / "configs" / "plans" / "p.yaml", {"session": "s1", "jobs": jobs or JOBS, **kw})


class Proc:
    def __init__(self, world: World, end: float, code: int, gb: float) -> None:
        self.world, self.end, self.code, self.gb, self.pid = world, end, code, gb, None
        self.returncode: int | None = None

    def poll(self) -> int | None:
        if self.returncode is None and self.world.t >= self.end:
            self.returncode = self.code
        return self.returncode


class World:
    """Fake clock, processes and nvidia-smi. Durations and exit codes by job id or model key."""

    def __init__(self, durations: dict[str, float], codes: dict[str, int] | None = None, total: float = 140.0):
        self.t, self.total, self.durations, self.codes = 0.0, total, durations, codes or {}
        self.started: list[tuple[float, str, dict[str, str]]] = []
        self.procs: list[Proc] = []

    def clock(self) -> float:
        return self.t

    def popen(self, cmd: list[str], **kw: Any) -> Proc:
        if cmd[1].endswith("prefetch.py"):
            name, gb = cmd[-1], 0.0
        elif cmd[1].endswith("check_cache.py"):
            name, gb = lanes.CacheCheck(cmd[-1], 0).id, float(kw["env"][gpu.ENV_GPU_GB])
        else:
            path = next(c for c in cmd if c.endswith(".yaml"))
            d = yaml.safe_load(Path(path).read_text())
            name, gb = d["id"], float(d.get("gpu_gb") or 0)
        self.started.append((self.t, name, kw["env"]))
        proc = Proc(self, self.t + self.durations.get(name, 1), self.codes.get(name, 0), gb)
        self.procs.append(proc)
        return proc

    def query(self) -> gpu.Card:
        used = sum(p.gb for p in self.procs if p.poll() is None)
        return gpu.Card("H200", self.total, self.total - used, used)

    def start(self, name: str) -> float:
        return next(t for t, n, _ in self.started if n == name)

    def env(self, name: str) -> dict[str, str]:
        return next(e for _, n, e in self.started if n == name)


def simulate(root: Path, world: World, plan: Path | None = None, **kw: Any) -> tuple[Lanes, dict]:
    runner = Lanes(
        load_plan(plan or make_plan(root), root),
        root,
        log_dir=root / "log" / "t",
        smoke=True,  # no git checks in these trees
        query=world.query,
        popen=world.popen,
        clock=world.clock,
        out=lambda msg: None,
        **kw,
    )
    for _ in range(1000):
        if not runner.step():
            break
        world.t += 1
    return runner, runner.summary()


def states(summary: dict) -> dict[str, str]:
    return {r["id"]: r["state"] for r in summary["jobs"]}


def test_the_repo_prefetch_list_and_plans_load():
    table = model_table(ROOT / "configs" / "prefetch.txt")
    s1 = session_models("session1", ROOT / "configs" / "prefetch.txt")
    assert s1[0] == "qwen3.5-0.8b" and "qwen3.8-27b" in s1 and "gemma-4-31b-it" in s1 and "qwen3-8b-base" in s1
    assert s1.index("nanbeige4.3-33b") == s1.index("qwen3.8-27b") + 1 and table["nanbeige4.3-33b"].weights_gb >= 40
    assert not {"qwen3.5-9b", "gemma-4-31b", "qwen3.6-27b", "qwen4-35b-a3b"} & set(s1)
    assert table["qwen3.6-27b"].sessions == () and session_models("next", ROOT / "configs" / "prefetch.txt") == [
        "qwen4-35b-a3b"
    ]  # the earlier primary in no session; the next model in its own download set
    assert round(sum(table[k].disk_gb for k in s1)) <= 245  # with Nanbeige4.3-33B (66.2 GB)
    for name in ("dryrun", "day1"):
        raw = yaml.safe_load((ROOT / "configs" / "plans" / f"{name}.yaml").read_text())
        assert set(raw) <= lanes.PLAN_KEYS and raw["session"] in ("dryrun", "session1")
    assert load_plan(ROOT / "configs" / "plans" / "dryrun.yaml", ROOT).jobs[1].lane == "cpu"


def test_plan_lanes_and_dependencies(root):
    plan = load_plan(make_plan(root), root)
    by = {j.id: j for j in plan.jobs}
    assert [j.id for j in plan.jobs] == [
        "sanity_small",
        "sanity_big",
        "sanity_g2",
        "e1_budget",
        "e2_harvest",
        "e2_probe",
    ]
    assert {i: j.lane for i, j in by.items()} == {
        "sanity_small": "small", "sanity_big": "big", "sanity_g2": "small",
        "e1_budget": "big", "e2_harvest": "big", "e2_probe": "cpu",
    }  # fmt: skip
    assert by["e1_budget"].after == {"sanity_big"} and by["sanity_big"].after == set()
    assert by["e2_probe"].after == {"sanity_big", "e2_harvest"}  # its params name the harvest's runs
    assert plan.downloads == ["qwen3.5-0.8b", "qwen3.8-27b", "gemma-2-9b", "qwen3guard-gen-0.6b"]


def test_references_match_run_names_not_prefixes():
    ids = ["harvest_budget", "harvest_budget_digitfree", "pick"]
    assert references({"a": "results/exp10_harvest/*_harvest_budget"}, ids) == {"harvest_budget"}
    assert references({"a": ["runs/explore/x/*_harvest_budget_digitfree/acts.npz"]}, ids) == {
        "harvest_budget_digitfree"
    }
    assert references({"a": {"b": "pick"}, "c": "picker"}, ids) == {"pick"}
    assert references({"n": 3}, ids) == set()


@pytest.mark.parametrize(
    "jobs, match",
    [
        (["jobs/explore/e9_*.yaml"], "matches no job spec"),
        ([{"job": "jobs/exp00_sanity/big.yaml", "lane": "cpu"}], "cpu lane iff"),
        ([{"job": "jobs/exp00_sanity/big.yaml", "needs": ["gemma-4-31b-it"]}], "does not download"),
        ([{"job": "jobs/exp00_sanity/big.yaml", "after": ["nope"]}], "not in the plan"),
        (["jobs/exp00_sanity/big.yaml", "jobs/exp00_sanity/big_again.yaml"], "appears twice"),
        ([{"job": "jobs/exp00_sanity/big.yaml", "if": 1}], "job entry"),
        ([{"job": "jobs/exp00_sanity/big.yaml", "when": "always"}], "when must be one of"),
    ],
)
def test_bad_plans_fail_at_load(root, jobs, match):
    write(root / "jobs/exp00_sanity/big_again.yaml", SPECS["jobs/exp00_sanity/big.yaml"])  # another file, same id
    with pytest.raises(ValueError, match=match):
        load_plan(make_plan(root, jobs), root)


def test_dependency_cycles_fail_at_load(root):
    write(root / "jobs/explore/c1.yaml", spec("c1", "qwen3.8-27b", 10, "exp11_geometry", explore=True, params={"x": "*_c2"}))  # fmt: skip
    write(root / "jobs/explore/c2.yaml", spec("c2", "qwen3.8-27b", 10, "exp11_geometry", explore=True, params={"x": "*_c1"}))  # fmt: skip
    with pytest.raises(ValueError, match="cycle"):
        load_plan(make_plan(root, ["jobs/explore/c1.yaml", "jobs/explore/c2.yaml"]), root)


def test_fits_needs_free_memory_and_room_in_the_declared_budgets():
    card = gpu.Card("H200", 140, 80, 60)
    assert fits(70, 60, card, 6)  # 80 free - 6 >= 70 and 60 + 70 <= 134
    assert not fits(75, 60, card, 6)  # not enough free
    assert not fits(70, 70, gpu.Card("H200", 140, 140, 0), 6)  # a neighbour still loading: 70 + 70 > 134


def test_jobs_start_as_their_models_land_and_lanes_share_the_card(root):
    world = World({"qwen3.5-0.8b": 2, "qwen3.8-27b": 10, "gemma-2-9b": 5, "sanity_big": 3, "e1_budget": 20})
    _, summary = simulate(root, world)
    assert set(states(summary).values()) == {"ok"}
    assert world.start("sanity_small") < world.start("sanity_big")  # 0.8B is down before the 27B
    assert world.start("sanity_big") >= 12 and world.start("e1_budget") > world.start("sanity_big")
    # the small lane runs Gemma-2-9B beside the big lane's e1 (70 + 22 + 6 <= 140)
    assert world.start("e1_budget") < world.start("sanity_g2") < world.start("e1_budget") + 20
    assert world.start("e2_probe") > world.start("e2_harvest")  # waits for the run it reads
    assert world.env("e2_probe")["CUDA_VISIBLE_DEVICES"] == "" and "OMP_NUM_THREADS" in world.env("e2_probe")
    assert world.env("e1_budget")[gpu.ENV_ENFORCE] == "1" and "CUDA_VISIBLE_DEVICES" not in world.env("e1_budget")
    assert world.env("e1_budget")[gpu.ALLOC_CONF] == gpu.EXPANDABLE  # every GPU job: expandable segments
    assert io.read_json(root / "log" / "t" / "summary.json")["jobs"][0]["id"] == "sanity_small"
    assert (root / "log" / "t" / "gpu.tsv").read_text().startswith("seconds\tused_gb")


def test_a_job_waits_while_the_card_is_full(root):
    write(root / "jobs/exp00_sanity/g2.yaml", spec("sanity_g2", "gemma-2-9b", 74))
    world = World({"qwen3.5-0.8b": 1, "qwen3.8-27b": 1, "gemma-2-9b": 1, "sanity_big": 30, "sanity_small": 1})
    simulate(root, world)
    assert world.start("sanity_g2") >= world.start("sanity_big") + 30  # 140 - 62 free, minus 6, < 74


def test_a_job_without_gpu_gb_takes_the_whole_card(root):
    write(root / "jobs/exp00_sanity/small.yaml", spec("sanity_small", "qwen3.5-0.8b", None))
    world = World({"qwen3.5-0.8b": 1, "qwen3.8-27b": 1, "gemma-2-9b": 1, "sanity_small": 30})
    _, summary = simulate(root, world)
    assert world.start("sanity_big") >= world.start("sanity_small") + 30
    assert gpu.ENV_ENFORCE not in world.env("sanity_small")  # nothing declared, nothing to enforce
    assert set(states(summary).values()) == {"ok"}


def test_a_failed_sanity_run_skips_its_model_and_nothing_else(root):
    world = World({}, codes={"sanity_big": 1})
    _, summary = simulate(root, world)
    assert states(summary) == {
        "sanity_small": "ok", "sanity_big": "error", "sanity_g2": "ok",
        "e1_budget": "skipped", "e2_harvest": "skipped", "e2_probe": "skipped",
    }  # fmt: skip


def test_a_failed_download_skips_the_jobs_that_need_it(root):
    world = World({}, codes={"gemma-2-9b": 1})
    _, summary = simulate(root, world)
    assert states(summary)["sanity_g2"] == "skipped" and summary["failed_downloads"] == ["gemma-2-9b"]
    assert states(summary)["e1_budget"] == "ok"


def test_preflight_refuses_what_cannot_finish(root):
    plan = load_plan(make_plan(root), root)
    runner = Lanes(plan, root, log_dir=root / "log" / "t", query=lambda: None, out=lambda m: None)
    with pytest.raises(SystemExit) as e:
        runner.preflight()
    msg = str(e.value)
    assert "sanity_big" in msg and "not a git repository" in msg  # real runs need a committed tree
    assert "make pin" in msg and "no GPU" in msg  # unpinned session models; no nvidia-smi
    explore_only = load_plan(make_plan(root, ["jobs/explore/e1_*.yaml"]), root)
    card = gpu.Card("H200", 140, 140, 0)
    Lanes(explore_only, root, query=lambda: card, out=lambda m: None).preflight()  # explore: no git, no pins


def test_preflight_refuses_a_confirmatory_spec_that_still_says_proposed(root):
    """The plan stops before it starts, not when the confirmatory job's turn comes (run.check_proposed)."""
    conf = spec("analyze_conf", "qwen3.8-27b", 0, "exp13_analyze", confirmatory=True, decision_rule="r",
                hypotheses={"h": {"prediction": "p"}}, controls=["c"], n={"rows": 1}, sesoi={"half_gap": 0.5},
                kl_budgets=[0.05], layer_rule="pick", params={"floor": 0.1})  # fmt: skip
    text = yaml.safe_dump(conf).replace("floor: 0.1", "floor: 0.1  # PROPOSED")
    write(root / "jobs" / "exp13_analyze" / "conf.yaml", text)
    plan = load_plan(make_plan(root, ["jobs/exp13_analyze/conf.yaml"]), root)
    with pytest.raises(SystemExit, match=r"analyze_conf: .*conf\.yaml is confirmatory but still has PROPOSED values: "
                                         r"params\.floor"):  # fmt: skip
        Lanes(plan, root, query=lambda: None, out=lambda m: None).preflight()


def test_preflight_warns_about_proposed_keys_in_the_specs_about_to_run(root):
    """Non-confirmatory specs (gates, harvests, picks) that still say PROPOSED run, with a WARNING naming each key;
    a job --skip-done skips is not about to run, so it gets none."""
    for rel, key in (("jobs/explore/e1_budget.yaml", "e1"), ("jobs/explore/e2_harvest.yaml", "e2")):
        d = yaml.safe_load((root / rel).read_text())
        write(root / rel, yaml.safe_dump({**d, "params": {"n": 4}}).replace("n: 4", f"n: 4  # PROPOSED ({key})"))
    e2 = root / "jobs/explore/e2_harvest.yaml"
    _ran(root / "runs/explore/exp10_harvest/20261205-000000_e2_harvest", "ok", io.sha256(e2))
    said: list[str] = []
    plan = load_plan(make_plan(root, ["jobs/explore/e1_*.yaml", "jobs/explore/e2_*.yaml"]), root)
    card = gpu.Card("H200", 140, 140, 0)
    Lanes(plan, root, query=lambda: card, out=said.append).preflight(skip_done=True)  # a warning, not a refusal
    warnings = [m for m in said if "WARNING" in m]
    assert len(warnings) == 1 and "e1_budget.yaml (e1_budget, not confirmatory) runs with PROPOSED values: params.n " \
        "(line" in warnings[0]  # fmt: skip
    assert {j.id: j.state for j in plan.jobs} == {"e1_budget": "waiting", "e2_harvest": "done", "e2_probe": "waiting"}


def _ran(run_dir: Path, status: str, spec_sha256: str | None) -> None:
    """A finished run dir: its manifest (with the spec's sha256 when given) and done.json."""
    io.write_json(run_dir / "manifest.json", {} if spec_sha256 is None else {"spec_sha256": spec_sha256})
    io.write_json(run_dir / "done.json", {"status": status})


def test_skip_done_skips_jobs_whose_newest_ok_run_ran_the_spec_as_it_is(root):
    """--skip-done skips a job only if its newest ok run's manifest records the spec file's sha256 as it is now; a
    spec edited since (or a run without the sha) runs again, and the runner says why."""
    e1 = root / "jobs/explore/e1_budget.yaml"
    _ran(root / "runs/explore/exp03_budget_gate/20261205-000000_e1_budget", "ok", io.sha256(e1))
    _ran(root / "runs/explore/exp10_harvest/20261205-000000_e2_harvest", "error", None)
    world = World({})
    said: list[str] = []
    plan = load_plan(make_plan(root, ["jobs/explore/e1_*.yaml", "jobs/explore/e2_*.yaml"]), root)
    runner = Lanes(plan, root, log_dir=root / "log" / "t", query=world.query, popen=world.popen, clock=world.clock,
                   out=said.append)  # fmt: skip
    runner.preflight(skip_done=True)
    assert {j.id: j.state for j in plan.jobs} == {"e1_budget": "done", "e2_harvest": "waiting", "e2_probe": "waiting"}
    assert not [m for m in said if "runs again" in m]  # no ok run of e2_*: nothing to explain
    write(e1, {**yaml.safe_load(e1.read_text()), "params": {"n": 2}})  # the spec changed after its ok run
    plan = load_plan(make_plan(root, ["jobs/explore/e1_*.yaml"]), root)
    Lanes(plan, root, log_dir=root / "log" / "t", query=world.query, popen=world.popen, clock=world.clock,
          out=said.append).preflight(skip_done=True)  # fmt: skip
    assert plan.jobs[0].state == "waiting"
    (msg,) = [m for m in said if "runs again" in m]
    assert "e1_budget runs again: its newest ok run 20261205-000000_e1_budget ran spec sha256" in msg
    assert io.sha256(e1)[:12] in msg
    _ran(root / "runs/explore/exp03_budget_gate/20261206-000000_e1_budget", "ok", io.sha256(e1))  # rerun: skipped
    _ran(root / "runs/explore/exp03_budget_gate/20261207-000000_e1_budget", "ok", None)  # newer, no sha recorded
    plan = load_plan(make_plan(root, ["jobs/explore/e1_*.yaml"]), root)
    said.clear()
    Lanes(plan, root, log_dir=root / "log" / "t", query=world.query, popen=world.popen, clock=world.clock,
          out=said.append).preflight(skip_done=True)  # fmt: skip
    assert plan.jobs[0].state == "waiting" and "(none recorded)" in " ".join(said)  # only the newest ok run counts


def test_gpu_query_reads_nvidia_smi(tmp_path, monkeypatch):
    fake = write(tmp_path / "bin" / "nvidia-smi", "#!/bin/sh\necho 'NVIDIA H200, 143771, 102400, 41371'\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")
    card = gpu.query()
    assert card is not None and card.name == "NVIDIA H200"
    assert card.total_gb == pytest.approx(140.4, abs=0.1) and card.free_gb == 100.0


def test_vllm_takes_the_declared_share(tmp_path, monkeypatch):
    card = gpu.Card("H200", 140, 140, 0)
    monkeypatch.delenv(gpu.ENV_GPU_GB, raising=False)
    assert gpu.vllm_utilization(card) == gpu.VLLM_DEFAULT
    monkeypatch.setenv(gpu.ENV_GPU_GB, "35")
    assert gpu.vllm_utilization(card) == 0.25
    monkeypatch.setattr(gpu, "query", lambda: card)
    seen: list[list[str]] = []

    def fake_vllm(cmd: list[str]) -> None:
        seen.append(cmd)
        out = cmd[cmd.index("--out") + 1]
        io.write_jsonl(out, [{"id": r["id"], "samples": ["x"]} for r in io.read_jsonl(cmd[cmd.index("--requests") + 1])])  # fmt: skip

    monkeypatch.setattr(sample, "run_command", fake_vllm)
    model = replace(sample.models.MODELS["qwen3.8-27b"], revision="r")
    sample.sample_rows(model, [{"id": "a", "prompt": "p", "prompt_ids": [1]}], tmp_path, "m", n=1, temperature=1.0,
                       max_tokens=1, seed=0)  # fmt: skip
    assert seen[0][seen[0].index("--gpu-memory-utilization") + 1] == "0.25"


def test_torch_memory_cap_waits_for_cuda_init(monkeypatch):
    import torch

    queued: list[Any] = []
    monkeypatch.setattr(torch.cuda, "_lazy_call", lambda fn, **kw: queued.append(fn), raising=False)
    assert gpu.cap_torch_memory(71.0, total_gb=140.0) == pytest.approx(0.5)
    assert len(queued) == 1  # applied when CUDA initialises, never before


def test_a_real_cpu_job_runs_end_to_end_through_the_runner(tmp_path):
    """Real processes and clock: `python -m curveline.run` in the plan's tree, CUDA hidden, summary read back."""
    write(tmp_path / "configs" / "prefetch.txt", TABLE)
    write(
        tmp_path / "scripts" / "exp99_env.py",
        "import os\n\ndef main(spec, run_dir):\n    (run_dir / 'cuda.txt').write_text(os.environ['CUDA_VISIBLE_DEVICES'])\n",
    )
    write(tmp_path / "jobs" / "exp99_env" / "a.yaml", spec("env_a", "qwen3.5-0.8b", 0, "exp99_env", explore=True))
    plan = write(tmp_path / "configs" / "plans" / "p.yaml", {"jobs": ["jobs/exp99_env/a.yaml"], "cpu_threads": 1})
    runner = Lanes(load_plan(plan, tmp_path), tmp_path, log_dir=tmp_path / "log" / "t", out=lambda m: None)
    summary = runner.run(poll_s=0.2)
    (row,) = summary["jobs"]
    assert row["state"] == "ok", (tmp_path / "log" / "t" / "env_a.log").read_text()
    run_dir = Path(row["run_dir"])
    assert run_dir.parent == tmp_path / "runs" / "explore" / "exp99_env" and (run_dir / "cuda.txt").read_text() == ""


def test_room_is_the_declared_budget_not_the_card(monkeypatch):
    monkeypatch.delenv(gpu.ENV_GPU_GB, raising=False)
    assert gpu.room_gb() is None
    monkeypatch.setenv(gpu.ENV_GPU_GB, "30")
    assert gpu.room_gb() == 30 - gpu.CONTEXT_GB  # nothing allocated yet (no CUDA here)


def _plans_with_templates(monkeypatch) -> dict[str, lanes.Plan]:
    """Every repo plan, a confirm spec not written yet (Gate C) read from its TEMPLATE."""
    real = lanes._expand

    def expand(pattern: str, root: Path) -> list[Path]:
        found = real(pattern, root)
        template = root / pattern.replace(".yaml", ".TEMPLATE.yaml")
        return found or ([template] if pattern.endswith("_confirm.yaml") and template.exists() else [])

    monkeypatch.setattr(lanes, "_expand", expand)
    return {p.stem: load_plan(p, ROOT) for p in sorted((ROOT / "configs" / "plans").glob("*.yaml"))}


SESSIONS = {  # the RUNBOOK's sessions 1-9: plan files merged per run (Qwen3.8-27B leads; the Nanbeige-led swap below)
    "day1": ["day1"],  # session 1 (phase 1)
    "confidence": ["known_curves", "confidence"],  # session 2: months (Gate A) is confidence / refusal's control
    "confidence_confirm": ["confidence_confirm"],
    "refusal": ["refusal"],  # session 3
    "refusal_confirm": ["refusal_confirm"],
    "replication_nanbeige": ["replication_nanbeige"],  # session 4: Nanbeige4.3-33B, the replication; phase 1 ends
    "replication_nanbeige_confirm": ["replication_nanbeige_confirm"],
    "gate_b": ["gate_b_qwen38"],  # session 5 (phase 2: the budget methods anchor)
    "gate_b_nanbeige": [
        "gate_b_nanbeige"
    ],  # session 5 only if Qwen's Gate B misses branch 1; else merged into session 8
    "budget_pilot": ["budget_pilot_qwen38"],  # session 5, after reading Gate B
    "budget_confirm": ["budget_confirm_qwen38"],  # session 6
    "lists": ["lists"],  # session 7: Qwen and Gemma
    "lists_confirm": ["lists_confirm"],
    "budget_replica": ["gate_b_nanbeige", "budget_pilot_nanbeige43_33b"],  # session 8; --skip-done: Gate B once
    "budget_replica_confirm": ["budget_confirm_nanbeige43_33b"],
    "replication": ["replication"],  # session 9: Gemma, the third model, on the safety rungs; exp14 again
    "replication_confirm": ["replication_confirm"],
}
# plans in no phase or session (no session key): they load and list only real specs or TEMPLATEs; the parked sycophancy
# rung (Zach, 2026-12-12) and Gemma's budget chain (the third model runs the safety rungs only)
PARKED = {
    "sycophancy",
    "sycophancy_confirm",
    "gate_b_gemma",
    "budget_pilot_gemma4_31b_it",
    "budget_confirm_gemma4_31b_it",
}
NANBEIGE_LEADS = {"budget_pilot": ["budget_pilot_nanbeige43_33b"],
                  "budget_confirm": ["budget_confirm_nanbeige43_33b"],
                  "budget_replica": ["budget_pilot_qwen38"],
                  "budget_replica_confirm": ["budget_confirm_qwen38"]}  # fmt: skip


def test_every_repo_plan_loads_and_the_runbook_names_its_plans(monkeypatch):
    plans = _plans_with_templates(monkeypatch)
    files = {p.stem for p in (ROOT / "configs" / "plans").glob("*.yaml")}
    # the screening plans (foils: task B's distractors; screen2: task A's 2026-12-13 fixes; final: task A's FINAL
    # SCREENING, 2026-12-15): RUNBOOK rows in the docs pass
    pending = {"screen", "foils", "screen2", "controls", "final", "final_ling"}
    assert {f for v in [*SESSIONS.values(), *NANBEIGE_LEADS.values()] for f in v} | {
        "dryrun"
    } | PARKED | pending == files
    assert all(plans[f].session is None for f in {"sycophancy", "sycophancy_confirm"})  # parked: no downloads
    runbook = (ROOT / "docs" / "RUNBOOK.md").read_text()
    for name, plan in plans.items():
        for j in plan.jobs:
            if isinstance(j.spec, lanes.CacheCheck):
                assert "make check-cache MODEL=" in runbook, (name, j.id)  # the RUNBOOK documents the command once
            elif name != "dryrun":  # each plan is the one list of its jobs; the RUNBOOK names the plan, not every job
                assert j.path.exists() or j.path.with_name(j.path.name.replace(".yaml", ".TEMPLATE.yaml")).exists(), (
                    j.path
                )
    for session in [*SESSIONS.values(), *NANBEIGE_LEADS.values()]:
        assert " ".join(f"configs/plans/{f}.yaml" for f in session) in runbook, session  # the RUNBOOK's command
    merged = {k: load_plan([ROOT / "configs" / "plans" / f"{f}.yaml" for f in v], ROOT) for k, v in SESSIONS.items()}
    by = {j.id: j for p in merged.values() for j in p.jobs}
    assert {"check_cache_qwen3_8_27b", "check_cache_gemma_4_31b_it"} <= {j.id for j in merged["day1"].jobs}
    assert "check_cache_qwen3_8_27b" in by["budget_steer_preview_qwen38"].after  # day 1: exp12 explore after the check
    assert not any(j.id.startswith("e1_") for j in merged["day1"].jobs)  # Gate B (exp03) is the day-1 behaviour job
    day1 = {j.id for j in merged["day1"].jobs}  # the rest of day 1: rung 2's bins on both models, no Gate B
    rung2 = {f"{t}_bins_{m}" for t in ("confidence", "refusal") for m in ("qwen38", "gemma4_31b_it")}
    assert (
        rung2 | {"months_curve_check_qwen38"} <= day1 and not {"budget_gate_qwen38", "budget_gate_gemma4_31b_it"} & day1
    )
    assert all("qwen3guard-gen-0.6b" in by[f"refusal_bins_{m}"].needs for m in ("qwen38", "gemma4_31b_it"))
    assert [j.id for j in merged["gate_b"].jobs] == ["budget_gate_qwen38"]
    assert [j.id for j in merged["gate_b_nanbeige"].jobs] == ["budget_gate_nanbeige43_33b"]
    assert "budget_gate_nanbeige43_33b" in by["harvest_budget_nanbeige43_33b_pilot"].after  # merged: waits for Gate B
    assert "known_curves_qwen38" in {j.id for j in merged["confidence"].jobs}
    assert "examples_budget_qwen38" in {j.id for j in merged["budget_pilot"].jobs}
    assert {"harvest_budget_qwen38_pilot", "harvest_budget_digitfree_qwen38_pilot"} <= by["geometry_budget_qwen38_pilot"].after  # fmt: skip
    assert {"harvest_budget_digitfree_nanbeige43_33b_pilot", "harvest_budget_nobudget_nanbeige43_33b_pilot"} <= {
        j.id for j in merged["budget_replica"].jobs}  # the Nanbeige guard harvests  # fmt: skip
    assert "lists_gate_qwen38" in by["harvest_lists_qwen38_pilot"].after  # task_params.kept_from
    assert "confidence_measure_qwen38" in by["harvest_confidence_commit_qwen38_pilot"].after  # answers_from
    assert "steer_budget_qwen38_confirm" in by["analyze_budget_qwen38_confirm"].after
    assert all(j.when == "gate_b" for j in by.values() if j.id.startswith(("steer_budget", "analyze_budget")))
    assert not any(j.when for j in by.values() if j.id.startswith(("harvest_budget", "geometry_budget")))
    assert "examples_confidence_qwen38" in {j.id for j in merged["confidence"].jobs}
    assert "examples_refusal_qwen38" in {j.id for j in merged["refusal"].jobs}
    assert not any("refusal" in j.id for j in [*merged["confidence"].jobs, *merged["confidence_confirm"].jobs])
    assert by["summary_headline"].lane == "cpu" and by["summary_headline"].needs == ()  # exp14: no model, no GPU
    # session 9: Gemma's rung-2 analyses beside the rest (results/); a run not made reads "missing"
    assert {"analyze_confidence_gemma4_31b_it_confirm", "analyze_refusal_gemma4_31b_it_confirm"} <= by[
        "summary_headline"
    ].after
    assert not any(j.id.startswith(("steer_budget", "steer_lists")) for j in merged["replication_confirm"].jobs)
    assert {"steer_budget_rotb_qwen38_pick", "geometry_budget_rotb_qwen38_pilot"} <= set(by)  # rotation B, session 5
    assert "geometry_budget_rotb_qwen38_pilot" in by["steer_budget_rotb_qwen38_pick"].after
    assert [j.id for j in merged["replication"].jobs].count(
        "known_curves_gemma4_31b_it"
    ) == 1  # its months control, once
    lead = load_plan([ROOT / "configs" / "plans" / f"{f}.yaml" for f in NANBEIGE_LEADS["budget_pilot"]], ROOT)
    assert {"known_curves_nanbeige43_33b", "steer_budget_nanbeige43_33b_pick"} <= {j.id for j in lead.jobs}
    # session 4: Nanbeige's sanity, cache check and bins first; its months control once; exp14 after its analyses
    nb = [j.id for j in merged["replication_nanbeige"].jobs]
    assert (
        nb[:2] == ["sanity_nanbeige43_33b", "check_cache_nanbeige4_3_33b"]
        and nb.count("known_curves_nanbeige43_33b") == 1
    )
    assert {"confidence_bins_nanbeige43_33b", "refusal_bins_nanbeige43_33b"} <= set(nb)
    assert "check_cache_nanbeige4_3_33b" in by["steer_confidence_nanbeige43_33b_pick"].after
    nbc = {j.id: j for j in merged["replication_nanbeige_confirm"].jobs}
    assert {"analyze_confidence_nanbeige43_33b_confirm", "analyze_refusal_nanbeige43_33b_confirm"} <= nbc[
        "summary_headline"
    ].after


def test_cpu_jobs_wait_for_a_model_only_when_they_run_it(root):
    plan = load_plan(make_plan(root), root)
    assert {j.id: j.needs for j in plan.jobs}["e2_probe"] == ()  # geometry: reads a harvest, loads no model
    dry = load_plan(ROOT / "configs" / "plans" / "dryrun.yaml", ROOT)
    assert dry.jobs[1].needs == ("qwen3.5-0.8b",)  # sanity on the CPU (params.device: cpu)


def test_runs_named_inside_task_params_are_dependencies(root):
    write(root / "jobs/explore/gate.yaml", spec("lists_gate", "qwen3.8-27b", 70, "exp04_lists_gate", explore=True))
    write(
        root / "jobs/explore/harvest.yaml",
        spec("lists_harvest", "qwen3.8-27b", 70, "exp10_harvest", explore=True,
             params={"task_params": {"kept_from": "results/exp04_lists_gate/*_lists_gate", "n": 3}}),
    )  # fmt: skip
    plan = load_plan(make_plan(root, ["jobs/explore/gate.yaml", "jobs/explore/harvest.yaml"]), root)
    assert plan.jobs[1].after == {"lists_gate"}


def test_cache_checks_gate_exp12_and_the_preflight_wants_one(root, monkeypatch):
    write(root / "jobs/explore/steer.yaml", spec("steer_x", "qwen3.8-27b", 100, "exp12_steer", explore=True))
    jobs = [{"check_cache": "qwen3.8-27b", "gpu_gb": 80}, "jobs/explore/steer.yaml", "jobs/explore/e1_*.yaml"]
    plan = load_plan(make_plan(root, jobs), root)
    check, steer, e1 = plan.jobs
    assert isinstance(check.spec, lanes.CacheCheck) and check.lane == "big" and check.needs == ("qwen3.8-27b",)
    assert steer.after == {check.id} and e1.after == set()  # only exp12 jobs wait for the check
    world = World({"check_cache_qwen3_8_27b": 5})
    simulate(root, world, make_plan(root, jobs))
    assert world.start("steer_x") >= world.start("check_cache_qwen3_8_27b") + 5
    assert world.env("check_cache_qwen3_8_27b")[gpu.ENV_GPU_GB] == "80.0"  # its batches fit its declaration
    card = gpu.Card("H200", 140, 140, 0)
    without = load_plan(make_plan(root, ["jobs/explore/steer.yaml"]), root)
    monkeypatch.delenv(lanes.NO_CACHE, raising=False)
    with pytest.raises(SystemExit, match=r"make check-cache MODEL=qwen3\.8-27b"):
        Lanes(without, root, query=lambda: card, out=lambda m: None).preflight()
    io.write_json(root / "cache" / "check_cache_qwen3.8-27b.json", {"passed": True})
    Lanes(without, root, query=lambda: card, out=lambda m: None).preflight()  # an earlier passed check will do
    monkeypatch.setenv(lanes.NO_CACHE, "1")
    with_check = load_plan(make_plan(root, jobs), root)
    Lanes(with_check, root, query=lambda: card, out=lambda m: None).preflight()
    assert with_check.jobs[0].state == "done"  # no cache, nothing to check


def test_an_analysis_waits_for_its_positive_control_run_but_never_needs_it(root):
    """Budget and lists exp13 read the Gemma-2-9B line-position run (exp01) as their positive control, a descriptive
    one: a plan that makes it waits for it to end, and goes on if it fails; a plan that does not make it starts
    without it (the preflight does not refuse)."""
    pc = {"source": "linepos", "run": "results/exp01_known_curves/*_known_curves_g2"}
    write(root / "jobs/explore/analyze.yaml", spec("analyze_x", "qwen3.8-27b", 0, "exp13_analyze", explore=True,
                                                   params={"positive_control": pc}))  # fmt: skip
    write(
        root / "jobs/explore/known.yaml", spec("known_curves_g2", "gemma-2-9b", 30, "exp01_known_curves", explore=True)
    )
    jobs = ["jobs/explore/known.yaml", "jobs/explore/analyze.yaml"]
    both = load_plan(make_plan(root, jobs), root)
    assert "known_curves_g2" in both.jobs[1].after and both.jobs[1].optional == {"known_curves_g2"}
    card = gpu.Card("H200", 140, 140, 0)
    Lanes(both, root, query=lambda: card, out=lambda m: None).preflight()
    alone = load_plan(make_plan(root, ["jobs/explore/analyze.yaml"]), root)
    Lanes(alone, root, query=lambda: card, out=lambda m: None).preflight()  # no exp01 run anywhere: fine
    world = World({"known_curves_g2": 5}, codes={"known_curves_g2": 1})
    _, summary = simulate(root, world, make_plan(root, jobs))
    assert states(summary) == {"known_curves_g2": "error", "analyze_x": "ok"}
    assert world.start("analyze_x") >= 5  # it waited for the control to end


def test_a_job_named_elsewhere_in_params_stays_a_hard_dependency(root):
    """Only the positive-control reference is optional: the same run named by another param still blocks."""
    pc = {"source": "linepos", "run": "results/exp01_known_curves/*_known_curves_g2"}
    params = {"positive_control": pc, "steer": "results/exp01_known_curves/*_known_curves_g2"}
    write(root / "jobs/explore/analyze.yaml", spec("analyze_x", "qwen3.8-27b", 0, "exp13_analyze", explore=True,
                                                   params=params))  # fmt: skip
    write(
        root / "jobs/explore/known.yaml", spec("known_curves_g2", "gemma-2-9b", 30, "exp01_known_curves", explore=True)
    )
    jobs = ["jobs/explore/known.yaml", "jobs/explore/analyze.yaml"]
    assert load_plan(make_plan(root, jobs), root).jobs[1].optional == set()
    _, summary = simulate(root, World({}, codes={"known_curves_g2": 1}), make_plan(root, jobs))
    assert states(summary) == {"known_curves_g2": "error", "analyze_x": "skipped"}


def test_a_failed_cache_check_skips_the_steering_jobs(root):
    write(root / "jobs/explore/steer.yaml", spec("steer_x", "qwen3.8-27b", 100, "exp12_steer", explore=True))
    jobs = [{"check_cache": "qwen3.8-27b", "gpu_gb": 80}, "jobs/explore/steer.yaml", "jobs/explore/e1_*.yaml"]
    _, summary = simulate(root, World({}, codes={"check_cache_qwen3_8_27b": 1}), make_plan(root, jobs))
    assert states(summary) == {"check_cache_qwen3_8_27b": "error", "steer_x": "skipped", "e1_budget": "ok"}


def _gate_b_world(root: Path, readout: str) -> list:
    """exp03 run on disk recommending `readout`, and a harvest / pick / analysis chain that reads it."""
    run = root / "results/exp03_budget_gate/20261208-000000_gate_b"
    io.write_json(run / "done.json", {"status": "ok"})
    io.write_json(run / "summary.json", {"recommended_primary": {"cue": readout if readout != "none" else "none",
                                                                 "readout": readout}})  # fmt: skip
    rf = {"readout_from": "results/exp03_budget_gate/*_gate_b"}
    write(root / "jobs/explore/h.yaml", spec("h", "qwen3.8-27b", 70, "exp10_harvest", explore=True, params=rf))
    write(root / "jobs/explore/pick.yaml", spec("pick", "qwen3.8-27b", 100, "exp12_steer", explore=True,
                                                params={**rf, "harvest": "runs/explore/exp10_harvest/*_h"}))  # fmt: skip
    write(root / "jobs/explore/an.yaml", spec("an", "qwen3.8-27b", 0, "exp13_analyze", explore=True,
                                              params={**rf, "steer": "runs/explore/exp12_steer/*_pick"}))  # fmt: skip
    write(root / "jobs/explore/other.yaml", spec("other", "qwen3.8-27b", 0, "exp14_summary", explore=True,
                                                 params={"runs": ["runs/explore/exp13_analyze/*_an"]}))  # fmt: skip
    io.write_json(root / "cache" / "check_cache_qwen3.8-27b.json", {"passed": True})
    return [
        "jobs/explore/h.yaml",
        {"job": "jobs/explore/pick.yaml", "when": "gate_b"},
        {"job": "jobs/explore/an.yaml", "when": "gate_b"},
        "jobs/explore/other.yaml",
    ]


def test_gate_b_none_stops_budget_steering_but_not_the_harvest(root):
    jobs = _gate_b_world(root, "none")
    _, summary = simulate(root, World({}), make_plan(root, jobs))
    assert states(summary) == {"h": "ok", "pick": "not_needed", "an": "not_needed", "other": "ok"}
    assert "no budget readout" in next(r["note"] for r in summary["jobs"] if r["id"] == "pick")


def test_gate_b_with_a_readout_runs_the_chain(root):
    jobs = _gate_b_world(root, "p_call")
    _, summary = simulate(root, World({}), make_plan(root, jobs))
    assert set(states(summary).values()) == {"ok"}
    assert lanes.gate_b(load_plan(make_plan(root, jobs), root).jobs[1].spec, root)[0] == "go"


def test_a_missing_gate_b_run_is_refused_before_the_plan_starts(root):
    jobs = _gate_b_world(root, "p_call")
    (root / "results/exp03_budget_gate/20261208-000000_gate_b/done.json").unlink()
    card = gpu.Card("H200", 140, 140, 0)
    with pytest.raises(SystemExit, match="no finished Gate B run"):
        Lanes(load_plan(make_plan(root, jobs), root), root, query=lambda: card, out=lambda m: None).preflight()


def test_merged_plans_run_once_per_job_and_share_a_session(root):
    a = write(root / "configs/plans/a.yaml", {"session": "s1", "jobs": ["jobs/exp00_sanity/big.yaml", "jobs/explore/e1_*.yaml"]})  # fmt: skip
    b = write(root / "configs/plans/b.yaml", {"jobs": ["jobs/explore/e1_*.yaml", "jobs/exp00_sanity/small.yaml"]})
    plan = load_plan([a, b], root)
    assert [j.id for j in plan.jobs] == ["sanity_big", "e1_budget", "sanity_small"] and plan.name == "a+b"
    assert plan.session == "s1"
    c = write(root / "configs/plans/c.yaml", {"session": "other", "jobs": ["jobs/exp00_sanity/small.yaml"]})
    with pytest.raises(ValueError, match="different sessions"):
        load_plan([a, c], root)


class Squatted(World):
    """A card with `outside` GB held by something that is not a plan job (an orphaned run, another process)."""

    def __init__(self, outside: float, *a: Any, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.outside = outside

    def query(self) -> gpu.Card:
        card = super().query()
        return gpu.Card(card.name, card.total_gb, card.free_gb - self.outside, card.used_gb + self.outside)


def test_a_job_that_never_fits_stalls_and_fails(root):
    """Nothing of the plan on the card and still no room: after stall_min the job fails as stalled, its dependants
    are skipped, and the rest of the plan goes on."""
    plan = make_plan(root, JOBS, stall_min=2)
    world = Squatted(90.0, {})  # 140 - 90 - 6 headroom < sanity_big's 62 GB
    runner, summary = simulate(root, world, plan)
    st = states(summary)
    assert st["sanity_big"] == "stalled" and "stalled: no room for gpu_gb 62" in runner.plan.jobs[1].note
    assert st["e1_budget"] == st["e2_harvest"] == "skipped" and st["sanity_small"] == st["sanity_g2"] == "ok"
    stalled_at = next(j for j in runner.plan.jobs if j.id == "sanity_big").stalled_since
    assert stalled_at is not None and world.t >= stalled_at + 120
    _, again = simulate(root, Squatted(90.0, {}), plan, stall_min=0)  # 0 = wait forever (bounded by simulate)
    assert states(again)["sanity_big"] == "waiting"


def test_waiting_behind_plan_jobs_never_stalls(root):
    write(root / "jobs/exp00_sanity/g2.yaml", spec("sanity_g2", "gemma-2-9b", 74))
    world = World({"qwen3.5-0.8b": 1, "qwen3.8-27b": 1, "gemma-2-9b": 1, "sanity_big": 300, "sanity_small": 1})
    _, summary = simulate(root, world, make_plan(root, JOBS, stall_min=1))
    assert set(states(summary).values()) == {"ok"} and world.start("sanity_g2") >= world.start("sanity_big") + 300


def _sleeper(pid_out: list) -> Any:
    """popen that runs a 60 s sleep in place of the job (same kwargs: its own session, cwd, log, env)."""
    import subprocess
    import sys

    def popen(cmd: list[str], **kw: Any) -> Any:
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], **kw)
        pid_out.append(proc)
        return proc

    return popen


def _cpu_plan(tmp_path: Path) -> lanes.Plan:
    write(tmp_path / "configs" / "prefetch.txt", TABLE)
    write(tmp_path / "jobs" / "exp99_env" / "a.yaml", spec("env_a", "qwen3.5-0.8b", 0, "exp99_env", explore=True))
    plan = write(tmp_path / "configs" / "plans" / "p.yaml", {"jobs": ["jobs/exp99_env/a.yaml"], "cpu_threads": 1})
    return load_plan(plan, tmp_path)


@pytest.mark.parametrize("sig", ["SIGTERM", "SIGHUP"])
def test_sigterm_and_sighup_stop_the_jobs_like_ctrl_c(tmp_path, sig):
    import signal

    procs: list = []
    runner = Lanes(_cpu_plan(tmp_path), tmp_path, log_dir=tmp_path / "log" / "t", popen=_sleeper(procs),
                   out=lambda m: None)  # fmt: skip
    before = signal.getsignal(getattr(signal, sig))

    def sleep(_: float) -> None:
        assert (tmp_path / lanes.LOCK).exists() and io.read_json(tmp_path / lanes.LOCK)["jobs"] == {
            "env_a": procs[0].pid
        }
        os.kill(os.getpid(), getattr(signal, sig))  # tmux kill-session / a closed ssh / `kill <runner>`

    with pytest.raises(KeyboardInterrupt, match=sig):
        runner.run(poll_s=0, sleep=sleep)
    assert procs[0].wait(timeout=10) is not None  # the job's process group got SIGTERM
    assert runner.plan.jobs[0].state == "error" and runner.plan.jobs[0].note == "interrupted"
    assert not (tmp_path / lanes.LOCK).exists() and signal.getsignal(getattr(signal, sig)) == before


ENGINE = """
import subprocess, sys, time
ignore = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)"
same = subprocess.Popen([sys.executable, "-c", ignore])  # vLLM's EngineCore: the job's group, ignores SIGTERM
own = subprocess.Popen([sys.executable, "-c", ignore], start_new_session=True)  # one in its own session
time.sleep(0.5)  # both have installed SIG_IGN
open(sys.argv[1], "w").write(f"{same.pid} {own.pid}")
time.sleep(120)  # the job itself dies on SIGTERM at once
"""


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc (Linux)")
def test_stop_kills_children_that_ignore_sigterm_after_the_job_exits(tmp_path):
    """A plan stop ends what the job started even when the job exits at once and its children ignore SIGTERM (a vLLM
    EngineCore held 61 GB after the foils plan was stopped, 2026-12-13), in the job's group or in a session of its
    own."""
    import contextlib
    import subprocess
    import sys
    import time

    pids_file = tmp_path / "pids"
    procs: list = []

    def popen(cmd: list[str], **kw: Any) -> Any:
        proc = subprocess.Popen([sys.executable, "-c", ENGINE, str(pids_file)], **kw)
        procs.append(proc)
        return proc

    runner = Lanes(_cpu_plan(tmp_path), tmp_path, log_dir=tmp_path / "log" / "t", popen=popen, out=lambda m: None)
    runner.step()
    assert runner.plan.jobs[0].state == "running"
    for _ in range(200):
        if pids_file.exists() and pids_file.read_text():
            break
        time.sleep(0.05)
    kids = [int(x) for x in pids_file.read_text().split()]
    try:
        assert len(kids) == 2 and all(_alive(q) for q in kids)
        t0 = time.monotonic()
        runner.stop(grace_s=2)
        assert procs[0].poll() is not None and not any(_alive(q) for q in kids)
        assert time.monotonic() - t0 < 15
        assert runner.plan.jobs[0].state == "error" and runner.plan.jobs[0].note == "interrupted"
    finally:
        for q in kids:
            with contextlib.suppress(ProcessLookupError):
                os.kill(q, 9)


def test_a_second_runner_is_refused_and_a_stale_lock_is_taken_over(tmp_path):
    import subprocess
    import sys

    lock = tmp_path / lanes.LOCK
    live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "curveline.lanes"])
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    orphan = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        io.write_json(lock, {"pid": live.pid, "plan": "day1", "since": "t", "jobs": {}})
        with pytest.raises(SystemExit, match="another lanes runner"):
            lanes.check_lock(tmp_path)
        io.write_json(lock, {"pid": dead.pid, "plan": "day1", "since": "t", "jobs": {"sanity_big": orphan.pid}})
        with pytest.raises(SystemExit, match=r"jobs still run: \['sanity_big'\]"):  # a --skip-done rerun would
            lanes.check_lock(tmp_path)  # relaunch it beside itself
        os.killpg(orphan.pid, 15)
        orphan.wait(timeout=10)
        assert lanes.check_lock(tmp_path) == lock  # stale: its runner and jobs are gone
    finally:
        for p in (live, orphan):
            p.kill()
            p.wait()
    procs: list = []
    runner = Lanes(_cpu_plan(tmp_path), tmp_path, log_dir=tmp_path / "log" / "t", popen=_sleeper(procs),
                   out=lambda m: None)  # fmt: skip

    def sleep(_: float) -> None:
        procs[0].kill()  # the job fails; the runner ends and removes the lock it took over

    runner.run(poll_s=0, sleep=sleep)
    assert io.read_json(tmp_path / "log" / "t" / "summary.json")["jobs"][0]["state"] == "error" and not lock.exists()
