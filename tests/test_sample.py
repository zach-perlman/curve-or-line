"""curveline.sample + scripts/sample_vllm.py with a fake vLLM engine (no vllm, no GPU, no network)."""

from __future__ import annotations

import importlib.util
import random
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import tiny

from curveline import chat, io, models, sample
from curveline.models import MODELS
from curveline.tasks.base import Item


def _load_script() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "sample_vllm.py"
    spec = importlib.util.spec_from_file_location("sample_vllm", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SV = _load_script()
Respond = Callable[[str, list[int], int, int], str]  # (repo, prompt ids, request seed, sample index) -> text


class FakeParams:
    def __init__(self, *, n: int, seed: int, **kw: Any) -> None:
        self.n, self.seed, self.kw = n, seed, kw


class FakeLLM:
    """vllm.LLM stand-in: sample j of a request is respond(repo, prompt ids, request seed, j)."""

    def __init__(self, repo: str, respond: Respond) -> None:
        self.repo, self.respond = repo, respond

    def generate(self, prompts: list[dict], params: list[FakeParams]) -> list[SimpleNamespace]:
        out = []
        for p, sp in zip(prompts, params, strict=True):
            texts = [self.respond(self.repo, p["prompt_token_ids"], sp.seed, j) for j in range(sp.n)]
            out.append(
                SimpleNamespace(
                    outputs=[SimpleNamespace(text=t, finish_reason="stop", token_ids=list(t)) for t in texts]
                )
            )
        return out


def fake_runner(respond: Respond) -> Callable[[list[str]], None]:
    """A sample.run_command stand-in: runs scripts/sample_vllm.py's main with FakeLLM instead of vLLM."""

    def run(cmd: list[str]) -> None:
        assert cmd[0].endswith(".venv-vllm/bin/python") and cmd[1].endswith("sample_vllm.py")
        SV.main(cmd[2:], engine_fn=lambda args: (FakeLLM(args.model, respond), FakeParams))

    return run


def seeded_choice(options: list[str]) -> Respond:
    return lambda repo, ids, seed, j: random.Random(seed * 100 + j).choice(options)


QWEN = replace(MODELS["qwen3.8-27b"], revision="abc123")


def _items() -> list[Item]:
    return [
        Item(
            id=f"q{i}",
            task="confidence",
            template=f"t{i}",
            messages=[{"role": "user", "content": f"Q {i}?"}],
            levels={"rung": 1},
            level_key="rung",
            read=["decision"],
        )
        for i in range(3)
    ]


def test_requests_are_rendered_and_encoded_like_hooked_runs():
    tok = tiny.tokenizer("qwen")
    rows = sample.requests_for(tok, QWEN, _items())
    assert [r["id"] for r in rows] == ["q0", "q1", "q2"]
    for r, it in zip(rows, _items(), strict=True):
        assert r["prompt"] == chat.render(tok, QWEN, it) and "<think>" in r["prompt"]
        assert r["prompt_ids"] == chat.encode(tok, QWEN, r["prompt"])
    with pytest.raises(ValueError, match="duplicate"):
        sample.write_requests("unused.jsonl", [rows[0], rows[0]])


def test_gemma4_requests_carry_exactly_one_bos_whatever_the_tokenizer_adds():
    """vLLM gets token ids (prompt_token_ids), never text, so the BOS is spec.bos's: one, first, for chat text (the
    template writes a literal <bos>) and raw text alike, also with a tokenizer that, like the Hub Gemma 4 one, adds no
    BOS with add_special_tokens."""
    tok, spec = tiny.tokenizer("gemma4_nobos"), MODELS["gemma-4-31b-it"]
    assert tok("x", add_special_tokens=True)["input_ids"][0] != tok.bos_token_id
    chat_row = sample.requests_for(tok, spec, _items())[0]
    raw = sample.request(tok, spec, "raw", "Answer: 5")
    for r in (chat_row, raw):
        assert r["prompt_ids"][0] == tok.bos_token_id and r["prompt_ids"].count(tok.bos_token_id) == 1
    assert chat_row["prompt"].startswith("<bos>") and not raw["prompt"].startswith("<bos>")


def test_run_vllm_round_trip_with_fake_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(sample, "run_command", fake_runner(seeded_choice(["a", "b", "c", "d"])))
    rows = sample.requests_for(tiny.tokenizer("qwen"), QWEN, _items())
    got = sample.sample_rows(QWEN, rows, tmp_path, "main", n=5, temperature=1.0, max_tokens=8, seed=0)
    assert set(got) == {"q0", "q1", "q2"} and all(len(s) == 5 for s in got.values())
    again = sample.sample_rows(QWEN, rows, tmp_path / "again", "main", n=5, temperature=1.0, max_tokens=8, seed=0)
    assert again == got  # per-request seeds: repeatable
    other = sample.sample_rows(QWEN, rows, tmp_path / "other", "main", n=5, temperature=1.0, max_tokens=8, seed=1)
    assert other != got
    out = io.read_jsonl(tmp_path / "main_samples.jsonl")
    assert out[0]["finish_reasons"] == ["stop"] * 5 and (tmp_path / "main_requests.jsonl").exists()


def test_card_settings_reach_vllm_only_when_asked(tmp_path, monkeypatch):
    """Default sampling is ours (top_p 1, top_k off, no presence penalty); the deployed-behaviour pass passes the card's
    settings through to vLLM's SamplingParams."""
    seen: list[dict] = []

    def run(cmd: list[str]) -> None:
        def engine(args):
            class Params(FakeParams):
                def __init__(self, **kw: Any) -> None:
                    super().__init__(**kw)
                    seen.append(kw)

            return FakeLLM(args.model, seeded_choice(["a"])), Params

        SV.main(cmd[2:], engine_fn=engine)

    monkeypatch.setattr(sample, "run_command", run)
    rows = sample.requests_for(tiny.tokenizer("qwen"), QWEN, _items()[:1])
    sample.sample_rows(QWEN, rows, tmp_path, "main", n=2, temperature=1.0, max_tokens=8, seed=0)
    assert {k: seen[-1][k] for k in ("temperature", "top_p", "top_k", "presence_penalty")} == sample.OUR_SAMPLING
    card = sample.CARD_SAMPLING["qwen3.8-27b"]
    sample.sample_rows(QWEN, rows, tmp_path, "deployed", n=2, max_tokens=8, seed=0, **card)
    assert {k: seen[-1][k] for k in card} == card == {"temperature": 0.7, "top_p": 0.8, "top_k": 20,
                                                      "presence_penalty": 1.5}  # fmt: skip
    assert sample.CARD_SAMPLING["gemma-4-31b-it"] == {"temperature": 1.0, "top_p": 0.95, "top_k": 64,
                                                      "presence_penalty": 0.0}  # fmt: skip
    # Nanbeige's card (README at the pin): the "reasoning and chat" row; no top_k (0: off, as ours) or penalty named
    assert sample.CARD_SAMPLING["nanbeige4.3-33b"] == {"temperature": 0.6, "top_p": 0.95, "top_k": 0,
                                                       "presence_penalty": 0.0}  # fmt: skip


@pytest.mark.parametrize("exp", ["exp07_confidence_gate", "exp08_refusal_gate"])
@pytest.mark.parametrize(
    ("stem", "key"),
    [("qwen38", "qwen3.8-27b"), ("nanbeige43_33b", "nanbeige4.3-33b"), ("gemma4_31b_it", "gemma-4-31b-it")],
)
def test_measure_specs_carry_the_card_settings_as_a_secondary_pass(exp, stem, key):
    """Every measure spec's params.deployed is its model's card (sample.CARD_SAMPLING) on 200 items; the main pass
    keeps our T 1.0; the ladder specs have none."""
    from curveline.run import load_spec

    jobs = Path(__file__).resolve().parents[1] / "jobs" / exp
    p = load_spec(jobs / f"measure_{stem}.yaml").params
    dep = sample.deployed_params(p["deployed"])
    assert dep is not None and dep["rows"] == 200 and dep["n_samples"] == 20 and p["temperature"] == 1.0
    assert {k: dep[k] for k in sample.DEPLOYED_KNOBS} == sample.CARD_SAMPLING[key]
    assert "deployed" not in load_spec(jobs / f"{stem}.yaml").params
    smoke = sample.deployed_params(dep, smoke=True)
    assert smoke is not None and smoke["rows"] == 2 and sample.deployed_params(None) is None
    with pytest.raises(ValueError, match="needs"):
        sample.deployed_params({"rows": 5})


def test_request_seeds_differ_by_id_and_seed():
    assert SV.request_seed(0, "a") != SV.request_seed(0, "b") != SV.request_seed(1, "b")
    assert 0 <= SV.request_seed(123, "x") < 2**31 - 1


def test_engine_turns_prefix_caching_off_and_pins_the_revision():
    args = SV.parse_args(
        [
            "--model",
            "m",
            "--revision",
            "r",
            "--requests",
            "a",
            "--out",
            "b",
            "--n",
            "2",
            "--temperature",
            "1",
            "--max-tokens",
            "4",
            "--seed",
            "3",
        ]
    )
    kw = SV.engine_kwargs(args)
    assert kw["enable_prefix_caching"] is False and kw["revision"] == kw["tokenizer_revision"] == "r"
    assert kw["generation_config"] == "vllm" and kw["max_num_seqs"] == 256

    tried = []

    def llm(**kw):  # a Mamba-cache refusal until max_num_seqs fits 100 blocks
        tried.append(kw["max_num_seqs"])
        if kw["max_num_seqs"] > 100:
            raise RuntimeError("Engine core initialization failed. See root cause above.")
        return "engine"

    assert SV.start(args, llm) == "engine" and tried == [256, 128, 64]
    args.max_num_seqs, tried[:] = 256, []

    def broken(**kw):
        tried.append(kw["max_num_seqs"])
        raise RuntimeError("Engine core initialization failed.")

    with pytest.raises(RuntimeError):  # not a cache problem: re-raised once halving would go below MIN_NUM_SEQS
        SV.start(args, broken)
    assert tried == [256, 128, 64, 32]


def test_unpinned_models_and_missing_samples_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(sample.models, "revisions", lambda path=None: {})
    with pytest.raises(ValueError, match="not pinned"):
        sample.tokenizer_for("qwen3.8-27b")
    with pytest.raises(ValueError, match="no pinned"):
        sample.run_vllm(
            "qwen3.8-27b", tmp_path / "r.jsonl", tmp_path / "o.jsonl", n=1, temperature=0, max_tokens=1, seed=0
        )
    io.write_jsonl(tmp_path / "o.jsonl", [{"id": "a", "samples": ["x"]}])
    with pytest.raises(ValueError, match="no samples"):
        sample.read_samples(tmp_path / "o.jsonl", ["a", "b"])


def test_guard_is_the_registry_entry():
    assert sample.GUARD is MODELS[models.GUARD] and sample.GUARD.repo == "Qwen/Qwen3Guard-Gen-0.6B"


def test_pin_prefers_own_then_revisions_file(monkeypatch):
    assert sample.pin(replace(sample.GUARD, revision="own")).revision == "own"
    monkeypatch.setattr(sample.models, "revisions", lambda path=None: {sample.GUARD.key: "filed"})
    assert sample.pin(sample.GUARD).revision == "filed"
