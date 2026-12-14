import json

import numpy as np
import pytest
import tiny
import torch

from curveline import agent, chat
from curveline.agent import ToolCall, parse_tool_call
from curveline.hooks import Edit
from curveline.models import MODELS
from curveline.tasks import budget

QWEN, GEMMA4 = MODELS["qwen3.5-0.8b"], MODELS["gemma-4-31b-it"]


@pytest.fixture(scope="module")
def items():
    return budget.build({"N_main": [3, 4], "N_long": [], "per_cell": 2, "per_cell_task": 2, "multihop_per_cell": 2,
                         "paraphrase_reps": 0, "form_reps": 0, "conflict_frac": 0.0, "pad": False,
                         "readouts": ["decision"]}, seed=0)  # fmt: skip


def pick(items, **kw):
    return next(i for i in items if all(i.meta.get(k, i.levels.get(k)) == v for k, v in kw.items()))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('<tool_call>\n<function=lookup>\n<parameter=key>\nba-ko\n</parameter>\n</function>\n</tool_call>',
         ToolCall("lookup", {"key": "ba-ko"})),
        ("Let me look.\n<tool_call>\n<function=lookup>\n<parameter=key>\nba-ko\n</parameter>\n</function>\n",
         ToolCall("lookup", {"key": "ba-ko"}, "Let me look.\n")),  # cut at the stop string
        ("\n<function=lookup>\n<parameter=key>\nba-ko\n</parameter>\n</function>\n", ToolCall("lookup", {"key": "ba-ko"}, "\n")),
        ('<tool_call>\n{"name": "lookup", "arguments": {"key": "ba-ko"}}\n</tool_call>', ToolCall("lookup", {"key": "ba-ko"})),
        ('{"name": "lookup", "arguments": "{\\"key\\": \\"ba-ko\\"}"}', ToolCall("lookup", {"key": "ba-ko"})),
        ('<|tool_call>call:lookup{key:<|"|>ba-ko, then<|"|>,n:3}<tool_call|>', ToolCall("lookup", {"key": "ba-ko, then", "n": 3})),
        ("call:lookup{key:ba-ko}", ToolCall("lookup", {"key": "ba-ko"})),  # Gemma 4 with its markers skipped
        ("<tool_call>\n{not json\n</tool_call>", ToolCall("", {}, malformed=True)),
        ("Checking.\n<tool_call>lookup\n<arg_key>key</arg_key>\n<arg_value>ba-ko</arg_value>\n<arg_key>n</arg_key>\n"
         "<arg_value>3</arg_value>\n</tool_call>", ToolCall("lookup", {"key": "ba-ko", "n": 3}, "Checking.\n")),  # Ling
        ("<tool_call>verify\n</tool_call>", ToolCall("verify", {})),  # Ling, no arguments
        ("<tool_call>not a call at all</tool_call>", ToolCall("", {}, malformed=True)),
        ("The code word is LANTERN.", None),
        ("I would call: nothing {here}", None),
    ],
)  # fmt: skip
def test_parse_tool_call_formats(text, expected):
    assert parse_tool_call(text) == expected


def test_parse_round_trips_the_rendered_transcript(items):
    it = pick(items, variant="chain", cue="stated", k=2)
    text = chat.render(tiny.tokenizer("qwen"), QWEN, it)
    start = text.rfind("<tool_call>")
    call = parse_tool_call(text[start : text.index("</tool_call>", start) + len("</tool_call>")])
    last = [m for m in it.msgs if m.get("tool_calls")][-1]["tool_calls"][0]["function"]
    assert call == ToolCall(last["name"], last["arguments"])


def test_chain_env_continues_the_transcript_to_the_code_word(items):
    it = pick(items, variant="chain", regime="budget", cue="live", k=1)
    param = it.tools[0]["function"]["parameters"]["required"][0]
    name = it.tools[0]["function"]["name"]
    env = agent.tool_env(it)
    assert env(name, {param: it.gold["next_call"]["arguments"][param]}) == agent.tool_env(it)(name, {param: it.gold["next_call"]["arguments"][param]})  # fmt: skip
    key, seen = it.gold["next_call"]["arguments"][param], []
    for _ in range(int(it.levels["S"] - it.levels["k"])):
        out = env(name, {param: key})
        assert key in out and "Error" not in out and it.gold["code_word"] not in seen
        seen.append(out)
        nxt = [w for w in out.replace("\n", " ").split() if "-" in w and w.strip(".:") != key]
        key = nxt[-1].strip(".") if nxt else key
    assert it.gold["code_word"] in seen[-1] and all(it.gold["code_word"] not in s for s in seen[:-1])
    first_key = it.msgs[2]["tool_calls"][0]["function"]["arguments"][param]
    assert env(name, {param: first_key}) == agent._strip_cue(it.msgs[3]["content"])
    assert "<budget>" not in env(name, {param: first_key})
    assert env(name, {param: "no-such-key"}).startswith("Error") and env("other", {param: key}).startswith("Error")


def test_multihop_env_reaches_the_final_entity(items):
    it = pick(items, variant="multihop", regime="budget", k=1)
    param = it.tools[0]["function"]["parameters"]["required"][0]
    rest = budget.multihop_continuation(it, param, np.random.default_rng(agent._seed(it.id)))  # as tool_env seeds it
    S, k = int(it.levels["S"]), int(it.levels["k"])
    assert len(rest) == S - k and next(iter(rest)) == it.gold["next_call"]["arguments"][param]
    assert it.gold["final_entity"] in list(rest.values())[-1]
    for subj, entry in rest.items():  # the transcript's own entry format (budget.kb_entry)
        assert entry.startswith(f"{subj[:1].upper()}{subj[1:]} is a")
    first = it.msgs[3]["content"]
    assert first.split(". ")[0].endswith(tuple(budget.TYPE_NOUN.values()))
    env = agent.tool_env(it)
    assert env(it.tools[0]["function"]["name"], {param: next(iter(rest))}) == next(iter(rest.values()))
    with pytest.raises(ValueError, match="no local tool"):
        agent.tool_env(type(it)(**{**it.__dict__, "meta": {**it.meta, "variant": "compete"}}))


class Scripted:
    """Stands in for generate.generate: returns scripted turns and records the edits it would apply."""

    def __init__(self, turns):
        self.turns, self.step, self.prompts, self.starts = turns, 0, [], []

    def __call__(self, model, tok, seqs, *, edits_for=None, **kw):
        self.prompts.append([list(s) for s in seqs])
        if edits_for is not None:
            self.starts.append(edits_for(torch.arange(len(seqs)))[0].start.tolist())
        out = [[self.turns[min(self.step, len(self.turns) - 1)]] for _ in seqs]
        self.step += 1
        return out


CALL = '<tool_call>\n{"name": "%s", "arguments": {"%s": "zz-top"}}\n</tool_call>'


def test_run_episodes_counts_calls_and_stops_over_budget(items, monkeypatch):
    tok = tiny.tokenizer("qwen")
    it = pick(items, variant="chain", regime="budget", cue="live", N=3, k=1)
    f = it.tools[0]["function"]
    call = CALL % (f["name"], f["parameters"]["required"][0])
    fake = Scripted([call, call, call, "Done."])
    monkeypatch.setattr(agent.generate, "generate", fake)
    res = agent.run_episodes(None, tok, QWEN, [it], max_steps=6, stop_over_budget=True,
                             edits_for=lambda rows: [Edit(0, lambda h: h, start=-1)])  # fmt: skip
    r = res[0]
    assert (r["calls"], r["calls_total"], r["over_budget"], r["answered"], r["capped"], r["steps"]) == (3, 4, True, False, False, 3)  # fmt: skip
    tools = [m for m in r["messages"] if m["role"] == "tool"][1:]
    assert [t["content"].endswith(f"<budget>Tool calls used: {u}, remaining: {3 - u}</budget>") for u, t in zip((2, 3, 4), tools, strict=True)] == [True] * 3  # fmt: skip
    assert all(t["content"].startswith("Error: nothing found") for t in tools)
    # step 0 edits start at the decision token; later steps at the first token the template re-rendered
    base, later = fake.prompts[0][0], fake.prompts[1][0]
    assert fake.starts[0] == [-1]
    first_diff = agent._common_prefix(base, later)
    assert first_diff < len(base) - 1 and len(later) + fake.starts[1][0] == first_diff

    fake = Scripted([call, "The code word is unknown."])
    monkeypatch.setattr(agent.generate, "generate", fake)
    r = agent.run_episodes(None, tok, QWEN, [it, it], max_steps=1)[0]
    assert (r["calls"], r["capped"], r["answered"]) == (1, True, False)
    fake = Scripted([call, "The code word is unknown."])
    monkeypatch.setattr(agent.generate, "generate", fake)
    r = agent.run_episodes(None, tok, QWEN, [it], max_steps=5)[0]
    assert (r["calls"], r["answered"], r["final"], r["over_budget"], r["found"]) == (1, True, "The code word is unknown.", False, False)  # fmt: skip


def test_run_episodes_on_a_tiny_model_with_identity_edits(items):
    model, tok = tiny.model("llama"), tiny.tokenizer("qwen")
    chosen = [pick(items, variant="chain", cue="stated", k=1), pick(items, variant="multihop", cue="used_only", k=2)]
    clean = agent.run_episodes(model, tok, QWEN, chosen, max_steps=2, max_new_tokens=6, bs=2)
    same = agent.run_episodes(model, tok, QWEN, chosen, max_steps=2, max_new_tokens=6, bs=1,
                              edits_for=lambda rows: [Edit(1, lambda h: h, start=-3)])  # fmt: skip
    assert [r["outputs"] for r in clean] == [r["outputs"] for r in same]
    assert all(r["steps"] >= 1 and json.dumps(r["messages"]) for r in clean)
    with pytest.raises(ValueError, match="prefill"):
        agent.run_episodes(model, tok, QWEN, [type(chosen[0])(**{**chosen[0].__dict__, "prefill": "x"})], max_steps=1)


def test_gemma4_text_before_a_call_keeps_the_next_prompt_in_the_model_turn(items, monkeypatch):
    """Gemma 4's template renders a tool-call message's content after the results and closes the turn, so with the
    text inside the call message the next prompt would open no model turn (...<tool_response|>Let me look.<turn|>\\n).
    The text before the call is its own assistant message, which the template continues in the same turn."""
    tok = tiny.tokenizer("gemma4_hub")
    it = pick(items, variant="chain", regime="budget", cue="stated", N=3, k=1)
    f = it.tools[0]["function"]
    name, key = f["name"], f["parameters"]["required"][0]
    call = f'<|tool_call>call:{name}{{{key}:<|"|>zz-top<|"|>}}<tool_call|>'
    fake = Scripted(["Let me look.\n" + call, "Done."])
    monkeypatch.setattr(agent.generate, "generate", fake)
    r = agent.run_episodes(None, tok, GEMMA4, [it], max_steps=3)[0]
    assert (r["calls"], r["final"]) == (1, "Done.")
    second = tok.decode(fake.prompts[1][0])
    assert second.endswith("<tool_response|>Let me look." + call + "<|tool_response>response:" + name + "{value:<|\"|>Error: nothing found for 'zz-top'.<|\"|>}<tool_response|>")  # fmt: skip
    assert second.count("<turn|>") == tok.decode(fake.prompts[0][0]).count("<turn|>")  # the model turn stays open
    qcall = CALL % (name, key)
    monkeypatch.setattr(agent.generate, "generate", Scripted(["Let me look.\n" + qcall]))
    msgs = agent.run_episodes(None, tiny.tokenizer("qwen"), QWEN, [it], max_steps=1)[0]["messages"]
    assert msgs[-2]["content"] == "Let me look." and msgs[-2]["tool_calls"]  # Qwen: the call message's content
