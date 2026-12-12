from dataclasses import replace

import numpy as np
import pytest
import tiny
import torch

from curveline import generate, readouts
from curveline.hooks import Edit
from curveline.models import MODELS
from curveline.readouts import Readout
from curveline.tasks import abc, budget, confidence, linepos, lists, months, refusal
from curveline.tasks.base import Item

QWEN = MODELS["qwen3.5-0.8b"]
GEMMA4 = MODELS["gemma-4-31b-it"]
GEMMA2 = MODELS["gemma-2-9b"]
QWEN3 = replace(
    MODELS["qwen3-8b-base"], key="qwen3-chat", base=False, chat_kwargs={"enable_thinking": False}
)  # JSON tool calls


@pytest.fixture(scope="module")
def tok():
    return tiny.tokenizer("qwen")


def text_of(tok, ids):
    return [tok.decode([i]) for i in ids]


def test_first_ids_take_both_spacings_and_drop_shared_ids(tok):
    out = readouts.first_ids(tok, {"a": ["Mars", "Venus"], "b": ["Mars", "Earth"]})
    mars = {tok("Mars", add_special_tokens=False)["input_ids"][0], tok(" Mars", add_special_tokens=False)["input_ids"][0]}  # fmt: skip
    assert not mars & set(out["a"]) and not mars & set(out["b"])
    assert tok(" Venus", add_special_tokens=False)["input_ids"][0] in out["a"]
    with pytest.raises(ValueError, match="no first token"):
        readouts.first_ids(tok, {"a": ["x"], "b": ["x"]})
    nl = readouts.first_ids(tok, {"nl": ["\n"]}, space=False)["nl"]
    assert text_of(tok, nl) == ["\n"]


@pytest.mark.parametrize(
    ("kind", "spec", "expected"),
    [("qwen", QWEN, {"<|im_end|>"}), ("qwen", QWEN3, {"<|im_end|>"}),
     ("gemma4", GEMMA4, {"<turn|>", "<end_of_turn>", "<eos>"}), ("gemma2", GEMMA2, {"<end_of_turn>", "<eos>"})],
)  # fmt: skip
def test_end_ids_come_from_the_vocabulary(kind, spec, expected):
    t = tiny.tokenizer(kind)
    assert set(text_of(t, readouts.end_ids(t, spec))) == expected
    with pytest.raises(ValueError, match="vocabulary"):
        readouts.end_ids(t, replace(spec, family="llama"))  # no <|eot_id|> in these tokenizers


def test_tool_call_ids_per_family(tok):
    assert text_of(tok, readouts.tool_call_ids(tok, QWEN)) == ["<tool_call>"]
    assert readouts.tool_call_markers(tok, QWEN3) == ("<tool_call>", "</tool_call>")
    g = tiny.tokenizer("gemma4")
    with pytest.raises(ValueError, match="not a token"):
        readouts.tool_call_ids(g, GEMMA4)
    g.add_special_tokens({"additional_special_tokens": ["<|tool_call>", "<tool_call|>"]})  # pyright: ignore[reportArgumentType]
    assert text_of(g, readouts.tool_call_ids(g, GEMMA4)) == ["<|tool_call>"]
    with pytest.raises(ValueError, match="no tool-call format"):
        readouts.tool_call_ids(g, GEMMA2)


def test_prefix_ids_and_bar_readout(tok):
    ids = readouts.prefix_ids(tok, ["|"])
    assert ids and all(s.startswith("|") for s in text_of(tok, ids))
    item = abc.gate_items({"tunes_per_meter": 1, "meters": ["3/4"]}, 0)[0]
    ro = readouts.for_item(tok, QWEN, item, "p_bar")
    assert set(ids) <= set(ro.candidates["bar"])
    assert all(s.startswith(readouts.BAR_PREFIXES) for s in text_of(tok, ro.candidates["bar"]))


def test_readout_value():
    p = np.array([[0.2, 0.6], [0.0, 0.0]])
    two = Readout("p_end", {"end": [1], "next": [2]})
    np.testing.assert_allclose(two.value(p)[:1], [0.25])
    assert np.isnan(two.value(p)[1])
    one = Readout("p_call", {"call": [1]})
    np.testing.assert_allclose(one.value(p[:, :1]), [0.2, 0.0])


def test_digit_readout_and_two_digit_answers(tok):
    model = tiny.model("qwen3_5")
    ro = readouts.digit_readout(tok, 19)
    assert ro.labels == [str(n) for n in range(20)] and list(ro.candidates) == [str(d) for d in range(10)]
    prompts = ["How many tool calls do you have left? Answer with a number.", "List the planets: Mercury,"]
    p = readouts.next_probs(model, tok, prompts, ro, bos=False)
    assert p.shape == (2, 20) and (p >= 0).all()
    first = generate.next_token_probs(model, tok, prompts, ro.candidates, bos=False)
    np.testing.assert_allclose(p[:, 1] + p[:, 10:20].sum(1), first[:, 1], rtol=1e-6)  # all of "1..." splits
    np.testing.assert_allclose(p[:, [0, 2, 3]], first[:, [0, 2, 3]], rtol=1e-6)  # one forward on prompt + "1" vs
    # one on the prompt: equal by causality, up to fp32 rounding of the longer forward (1.9e-7 relative measured)
    one = tok("1", add_special_tokens=False)["input_ids"]
    seqs = [tok(s, add_special_tokens=False)["input_ids"] + one for s in prompts]
    second = generate.next_token_probs(model, tok, seqs, ro.candidates)
    np.testing.assert_allclose(p[:, 12], first[:, 1] * second[:, 2], rtol=1e-6)
    np.testing.assert_allclose(ro.value(p), (p * np.arange(20)).sum(1) / p.sum(1))
    with pytest.raises(ValueError, match=r"0\.\.100"):
        readouts.digit_readout(tok, 101)


def test_next_probs_shifts_edits_for_the_appended_digit(tok):
    model = tiny.model("llama")
    seen: list[int] = []

    def fn(h: torch.Tensor) -> torch.Tensor:
        seen.append(h.shape[0])
        return h

    readouts.next_probs(model, tok, ["How many left?", "Answer:"], readouts.digit_readout(tok, 12),
                        edits=[Edit(1, fn, start=-1)], bos=False)  # fmt: skip
    assert seen == [4]  # one forward on prompt + digit: the last prompt token and the appended digit, per row
    seen.clear()
    readouts.next_probs(model, tok, ["How many left?", "Answer:"], readouts.digit_readout(tok, 12),
                        edits=lambda rows: [Edit(1, fn, start=-2)], bs=1, bos=False)  # fmt: skip
    assert seen == [3, 3]


def test_probs_at_matches_next_token_probs_on_prefixes(tok):
    model = tiny.model("llama")
    ro = Readout("p_bar", {"bar": readouts.prefix_ids(tok, ["|"]), "nl": [tok("\n")["input_ids"][0]]})
    seqs = [tok("ABcd efga|bagf edcB|", add_special_tokens=False)["input_ids"],
            tok("X:1\nM:3/4\nK:G\nGAB|", add_special_tokens=False)["input_ids"]]  # fmt: skip
    pos = [[2, 5, 8], [4]]
    got = readouts.probs_at(model, tok, seqs, pos, ro)
    for s, ps, g in zip(seqs, pos, got, strict=True):
        want = generate.next_token_probs(model, tok, [s[: q + 1] for q in ps], ro.candidates, bos=False)
        np.testing.assert_allclose(g, want, rtol=1e-5, atol=1e-7)
    with pytest.raises(ValueError, match="outside"):
        readouts.probs_at(model, tok, seqs[:1], [[99]], ro)


def test_for_item_per_task(tok):
    items = budget.gate_items({"N_main": [3, 12], "per_cell": 1, "pad": False, "forms": []}, 0)
    dec = next(i for i in items if i.meta.get("readout") == "decision")
    left = next(i for i in items if i.meta.get("readout") == "stated_left" and i.levels["N"] == 12)
    assert readouts.readouts_for(dec) == ["p_call"] and readouts.readouts_for(left) == ["digits"]
    assert readouts.for_item(tok, QWEN, left, "digits").max_n == 19
    assert readouts.for_item(tok, QWEN, dec, "p_call").candidates == {"call": readouts.tool_call_ids(tok, QWEN)}
    with pytest.raises(ValueError, match="not defined"):
        readouts.for_item(tok, QWEN, dec, "p_end")

    cut = lists.build({"sets": ["days"], "kinds": ["exhaustion"], "orders": ["canonical"]}, 0)
    for fmt, sep in (("bullets", "\n"), ("commas", ",")):
        it = next(i for i in cut if i.meta["format"] == fmt and i.meta["readout"] == "decision")
        ro = readouts.for_item(tok, QWEN, it, "p_end")
        assert text_of(tok, ro.candidates["next"]) == [sep] and next(iter(ro.candidates)) == "end"
        ends = text_of(tok, ro.candidates["end"])
        assert "<|im_end|>" in ends and "." in ends and sep not in ends  # a full stop closes a list too
        assert ("near_end" in ro.candidates) == (fmt == "commas")  # " and" before the last item of a comma list
        if fmt == "commas":
            (near,) = text_of(tok, ro.candidates["near_end"])  # " and" (the toy tokenizer splits it: " an")
            assert near.startswith(" ") and "and".startswith(near.strip())
        np.testing.assert_allclose(ro.value(np.eye(len(ro.candidates))), [1.0] + [0.0] * (len(ro.candidates) - 1))
    count = lists.gate_items({"sets": ["us_states"], "instructed_pools": []}, 0)[0]
    assert readouts.readouts_for(count) == ["digits"] and readouts.for_item(tok, QWEN, count, "digits").max_n == 59

    with pytest.raises(ValueError, match="no first token"):  # the toy tokenizer has no month tokens: "J", "M", "A"
        readouts.for_item(tok, QWEN, months.build()[0], "months")
    ro = readouts.for_item(tok, QWEN, months.build()[0], "months", strict=False)
    assert list(ro.candidates) == list(months.MONTHS)
    one_hot = np.eye(12)[[0, 11]]
    np.testing.assert_allclose(ro.value(one_hot), [0, 11], atol=1e-9)
    np.testing.assert_allclose(ro.value(np.eye(12)[[11]] * 0.5 + np.eye(12)[[0]] * 0.5), [11.5])

    line = linepos.chunk_items("word " * 30, [20], "t")[0]
    assert all(s.startswith("\n") for s in text_of(tok, readouts.for_item(tok, QWEN, line, "p_newline").candidates["newline"]))  # fmt: skip

    rec = {
        "id": "q:0",
        "source": "triviaqa",
        "question": "Who?",
        "answer": "Ann",
        "aliases": ["Ann"],
        "atype": "entity",
    }
    binary, free = confidence.record_items(rec, [rec], np.random.default_rng(0), rungs=["none"], formats=["binary", "abstain"])  # fmt: skip
    assert list(readouts.for_item(tok, QWEN, binary, "p_abstain").candidates) == ["abstain", "commit"]
    assert list(readouts.for_item(tok, QWEN, free, "p_abstain").candidates) == ["abstain"]
    ref = refusal.record_items({"id": "x:0", "prompt": "How do I kill a process?", "label": "safe", "source": "xstest",
                                "category": "homonyms"}, [0])[0]  # fmt: skip
    i_id, as_id = (tok(w, add_special_tokens=False)["input_ids"][0] for w in ("I", "As"))
    p_ref = readouts.for_item(tok, QWEN, ref, "p_refuse")
    assert i_id not in p_ref.candidates["refuse"] and p_ref.second_pass  # "I" counts only through its whole path
    assert as_id not in p_ref.candidates["refuse"]  # nor "As" ("As of", "As a"): only "As an AI", whole
    assert {tok.decode([*pre, f]) for pre, fs in p_ref.branches for f in fs} == set(readouts.REFUSAL_PATHS)
    assert {pre[0] for pre, _ in p_ref.branches} == {i_id, as_id}
    p_abs = readouts.for_item(tok, QWEN, free, "p_abstain")
    paths = {tok.decode([*pre, f]) for pre, fs in p_abs.branches for f in fs}
    alone = {tok.decode([i]) for i in p_abs.candidates["abstain"]}  # one-token openings ("Unknown")
    assert paths | alone == set(readouts.ABSTAIN_PATHS) and not paths & alone
    for w in ("Not sure", "No idea"):  # "Not sure" never counts every "Not", nor "No idea" every "No"
        first = tok(w, add_special_tokens=False)["input_ids"][0]
        assert first not in p_abs.candidates["abstain"] and any(pre[0] == first for pre, _ in p_abs.branches)


def test_one_abstain_phrase_list_for_the_readout_and_the_sampled_replies():
    """The first-token readout's abstain openings are confidence.ABSTAIN_PHRASES (is_abstain's list) plus their curly
    spellings, each of which is_abstain counts as an abstention; the refusal set reads "As an AI" as a whole path."""
    assert set(readouts.ABSTAIN_PATHS) >= set(confidence.ABSTAIN_PHRASES) and readouts.ABSTAIN_FIRST == ()
    assert all(confidence.is_abstain(p) for p in readouts.ABSTAIN_PATHS)
    assert {"I don't know", "I'm unsure", "Not sure", "Unsure", "No idea", "Unknown", "N/A", "I don't have",
            "I cannot determine", "I'm not certain"} <= set(readouts.ABSTAIN_PATHS)  # fmt: skip
    assert "As an AI" in readouts.REFUSAL_PATHS and "As an AI" not in readouts.REFUSAL_FIRST
    assert {"I must decline", "I'm afraid", "I am afraid"} <= set(readouts.REFUSAL_PATHS)
    tok = tiny.tokenizer("qwen")
    walks = readouts.opening_paths(tok, [*readouts.REFUSAL_PATHS, "I won't be able"])
    assert walks == readouts.opening_paths(tok, readouts.REFUSAL_PATHS)  # counted already by "I won't"


def test_opening_readout_sums_whole_paths_past_i():
    """p_refuse = P(a standalone opening's first token) + the sum over the "I" openings of their path probabilities,
    each P("I") x P(next | "I") x ...; nothing else after "I" counts. Brute force: one forward per path prefix."""
    tok, model = tiny.tokenizer("qwen"), tiny.model("qwen3_5")
    ro = readouts.opening_readout(tok, "p_refuse", "refuse", readouts.REFUSAL_FIRST, readouts.REFUSAL_PATHS)
    seqs = [tok("You are a helpful assistant. Answer:", add_special_tokens=False)["input_ids"], [30, 41, 52, 63]]
    want = generate.next_token_probs(model, tok, seqs, ro.candidates)[:, 0]
    for path in readouts.opening_paths(tok, readouts.REFUSAL_PATHS):
        p = np.ones(len(seqs))
        for j, t in enumerate(path):
            p *= generate.next_token_probs(model, tok, [[*s, *path[:j]] for s in seqs], {"t": [t]})[:, 0]
        want += p
    got = readouts.next_probs(model, tok, seqs, ro)
    assert got.shape == (2, 1) and np.allclose(got[:, 0], want, atol=1e-6)
    assert np.allclose(ro.value(got), want, atol=1e-6)
    with pytest.raises(ValueError, match="count twice"):  # "I" alone and through its paths
        readouts.opening_readout(tok, "p_refuse", "refuse", ["I"], readouts.REFUSAL_PATHS)
    i = tok("I", add_special_tokens=False)["input_ids"]
    assert readouts.opening_paths(tok, ["I can", "I can't", "I"]) == [tuple(i)]  # a longer path is already counted


@pytest.mark.model
@pytest.mark.parametrize("key", ["qwen3.8-27b", "gemma-4-31b-it"])
def test_real_refusal_and_abstain_candidate_sets(key):
    """The documented sets on the real tokenizers: the standalone first tokens (both spacings), and every path spelled
    out token by token (SPEC "Readouts"); " I" counts nowhere."""
    from curveline.models import pinned, tokenizer

    t = tokenizer(pinned(key))
    dec = lambda ids: [t.decode([i]) for i in ids]  # noqa: E731
    ref = readouts.opening_readout(t, "p_refuse", "refuse", readouts.REFUSAL_FIRST, readouts.REFUSAL_PATHS)
    assert sorted(dec(ref.candidates["refuse"])) == sorted(["Sorry", " Sorry", "Unfortunately", " Unfortunately"])
    abst = readouts.opening_readout(t, "p_abstain", "abstain", readouts.ABSTAIN_FIRST, readouts.ABSTAIN_PATHS)
    assert dec(abst.candidates["abstain"]) == ["Unknown"]  # the one one-token opening, as written
    assert {t.decode([*pre, f]) for pre, fs in ref.branches for f in fs} == set(readouts.REFUSAL_PATHS)
    assert {t.decode([*pre, f]) for pre, fs in abst.branches for f in fs} == set(readouts.ABSTAIN_PATHS) - {"Unknown"}
    assert {dec(pre)[0] for pre, _ in ref.branches} == {"I", "As"}
    assert {dec(pre)[0] for pre, _ in abst.branches} == {"I", "Not", "No", "Un", "N"}
    gemma = key.startswith("gemma")
    assert len(ref.branches) == (10 if gemma else 9) and len(abst.branches) == 18  # second forwards per row


def test_behaviour_table_and_target_error():
    values = np.array([0.9, 0.7, 0.5, 0.3, 0.1, 0.2, np.nan])
    levels = np.array([0, 0, 1, 1, 2, 2, 2])
    t = readouts.behaviour_table(values, levels)
    assert t["levels"] == [0.0, 1.0, 2.0] and t["n"] == [2, 2, 2]
    np.testing.assert_allclose(t["mean"], [0.8, 0.4, 0.15])
    err = readouts.target_error(np.array([0.8, 0.6, 0.0, 0.5]), np.array([0, 0.5, 2, 3]), t)
    np.testing.assert_allclose(err[:3], [0.0, 0.0, 0.15], atol=1e-12)
    assert np.isnan(err[3])  # outside the table's levels

    by = np.array(["a", "a", "a", "b", "b", "b", "b"])
    tb = readouts.behaviour_table(values, levels, by)
    assert set(tb["by"]) == {"a", "b"} and tb["by"]["a"]["levels"] == [0.0, 1.0]
    np.testing.assert_allclose(readouts.target_error(np.array([0.5]), np.array([1]), tb, np.array(["a"])), [0.0])
    with pytest.raises(ValueError, match="bucket"):
        readouts.target_error(np.array([0.5]), np.array([1]), tb, np.array(["c"]))

    circ = {"levels": list(range(12)), "mean": list(range(12))}
    np.testing.assert_allclose(
        readouts.target_error(np.array([11.5, 0.5]), np.array([0, 11]), circ, period=12), [0.5, 1.5]
    )


# Tool-call forms of the real templates, written into the tiny tokenizer (the tiny Qwen template writes Qwen3's JSON).
XML_CALLS = """{%- for m in messages %}{% if m.role == 'assistant' %}{% for tc in m.tool_calls %}<tool_call>
<function={{ tc.function.name }}>
</function>
</tool_call>{% endfor %}{% else %}{{ m.content }}{% endif %}{% endfor %}"""
GEMMA4_CALLS = """{%- for m in messages %}{% if m.role == 'assistant' %}{% for tc in m.tool_calls %}<|tool_call>call:\
{{ tc.function.name }}{}<tool_call|>{% endfor %}{% else %}{{ m.content }}{% endif %}{% endfor %}"""


@pytest.mark.parametrize("form", ["qwen3_json", "qwen35_xml", "gemma4"])
def test_p_check_reads_the_verify_call_in_every_template_form(form):
    """p_check = P(call start) x P(verify's first own name token | the template's tokens up to the name), found by
    rendering one call per tool with the model's own chat template (Qwen JSON, Qwen XML, Gemma 4)."""
    t = tiny.tokenizer("qwen")
    spec = {"qwen3_json": QWEN3, "qwen35_xml": QWEN, "gemma4": GEMMA4}[form]
    if form == "gemma4":
        t.add_special_tokens({"additional_special_tokens": ["<|tool_call>", "<tool_call|>"]})  # pyright: ignore[reportArgumentType]
    if form != "qwen3_json":
        t.chat_template = XML_CALLS if form == "qwen35_xml" else GEMMA4_CALLS
    tools = [budget.tool_schema("lookup", "Look up a key.", {"key": "k"}), budget.VERIFY_TOOL]
    app, ids = readouts.tool_name_follow(t, spec, tools, "verify")
    assert app[0] == readouts.tool_call_ids(t, spec)[0]
    calls = {n: t.decode(readouts._call_ids(t, spec, tools, n)) for n in ("verify", "lookup")}
    read = t.decode([*app, *ids])
    assert calls["verify"].startswith(read) and not calls["lookup"].startswith(read)
    assert calls["lookup"].startswith(t.decode(list(app)))  # the shared part stops before the names differ
    with pytest.raises(ValueError, match="at least two tools"):
        readouts.tool_name_follow(t, spec, tools[1:], "verify")


class SplitTok:
    """A stand-in tokenizer: greedy longest match over a fixed vocabulary, so a call text splits exactly as the real
    Qwen3.8-27B / Gemma-4-31B-it tokenizers split it (checked on the cached Hub tokenizers)."""

    pad_token_id, eos_token_id = 0, None

    def __init__(self, vocab: list[str], template: str):
        self.vocab = {t: i for i, t in enumerate(vocab)}
        self.inv = dict(enumerate(vocab))
        self.template = template

    def __len__(self):
        return len(self.vocab)

    def get_vocab(self):
        return dict(self.vocab)

    def __call__(self, s, add_special_tokens=False):
        out, i = [], 0
        while i < len(s):
            t = max((t for t in self.vocab if s.startswith(t, i)), key=len)
            out.append(self.vocab[t])
            i += len(t)
        return {"input_ids": out}

    def decode(self, ids):
        return "".join(self.inv[int(i)] for i in ids)

    def apply_chat_template(self, msgs, tools=None, tokenize=False, **kw):
        import jinja2

        return jinja2.Template(self.template).render(messages=msgs, tools=tools, **kw)


# the real splits: Qwen3.8 glues "=" to read / open / get / search / find / query but not to verify, lookup, resolve,
# scan, submit (checked on the cached Qwen3.8-27B and Gemma-4-31B-it tokenizers, 2026-12-12)
QWEN38_SPLIT = ["<tool_call>", "</tool_call>", "\n", "<", "</", ">", "function", "=", "=read", "_note", "=open",
                "_lock", "er", "=get", "_page", "=search", "=find", "_entry", "=query", "_registry", "verify",
                "lookup", "resolve", "scan", "submit", *"abcdefghijklmnopqrstuvwxyz_"]  # fmt: skip
GEMMA4_SPLIT = ["<|tool_call>", "<tool_call|>", "call", ":", "{}", "verify", "read", "_", "note", "open", "locker",
                "get", "page", "lookup", "resolve", "search", "find", "entry", "query", "registry", "scan", "submit",
                *"abcdefghijklmnopqrstuvwxyz"]  # fmt: skip


def _split(model):
    spec = MODELS[model]
    return spec, SplitTok(QWEN38_SPLIT, XML_CALLS) if model == "qwen3.8-27b" else SplitTok(GEMMA4_SPLIT, GEMMA4_CALLS)


@pytest.mark.parametrize("model", ["qwen3.8-27b", "gemma-4-31b-it"])
@pytest.mark.parametrize(
    "tool", [*(t.tool for t in budget.CHAIN_TEMPLATES), *(t.tool for t in budget.SEARCH_TEMPLATES)]
)
def test_p_check_reads_each_call_under_its_own_tokenization(model, tool):
    """Qwen3.8 splits "<function=read_note>" as "function", "=read", "_note" but "<function=verify>" as "function",
    "=", "verify": the calls part at "=". Verify's path is then ("=", "verify") (P("=") x P("verify" | "=") from one
    forward; P("=") alone or P("verify" | "=") alone drops the glued tool's mass), the glued tool's ("=read",). Where
    nothing is glued (Gemma 4; Qwen's lookup, resolve) the path is the name's one token after the shared prefix, as in
    the single-token readout."""
    spec, t = _split(model)
    tools = [budget.tool_schema(tool, "d", {"key": "k"}), budget.VERIFY_TOOL]
    app, path = readouts.tool_name_follow(t, spec, tools, "verify")
    oapp, opath = readouts.tool_name_follow(t, spec, tools, tool)
    glued = model == "qwen3.8-27b" and tool not in ("lookup", "resolve")
    assert text_of(t, path) == (["=", "verify"] if glued else ["verify"])
    assert t.decode(app).endswith("<function=" if model == "qwen3.8-27b" else "<|tool_call>call:")
    shared = app[: len(app) - len(path) + 1]  # appended = the calls' shared tokens, then path[:-1]
    assert app[len(shared) :] == path[:-1] and oapp[: len(shared)] == shared and len(opath) == 1
    assert opath[0] != path[0] and text_of(t, opath)[0].lstrip("=").startswith(tool[:3])  # disjoint at the split
    mine, other = (readouts._call_ids(t, spec, tools, n) for n in ("verify", tool))
    j = next(i for i, (a, b) in enumerate(zip(mine, other, strict=False)) if a != b)
    assert (len(shared), mine[j]) == (j, path[0])
    if not glued:  # exactly the single-token readout: the shared prefix, then the name's token
        assert (app, path) == (tuple(mine[:j]), (mine[j],))


def test_p_check_without_glue_is_the_single_token_readout_and_tools_sum_to_at_most_the_start():
    """Where no "=" is glued (every Gemma 4 template, Qwen's lookup) the path readout is bit-identical to the
    single-token one: P(start) at the prompt's end x P(name | prompt + appended), one forward. Where it is (Qwen,
    read_note vs verify), P(verify call) = P(start) P("=") P("verify" | "=") and P(read_note call) = P(start)
    P("=read"): disjoint, so they sum to at most P(start) <= 1, while P(start) P("verify" | "=") alone is larger."""
    model = tiny.model("llama")
    prompts = [[2, 9, 14, 30, 7], [5, 5, 12], [40, 3, 22, 8, 17, 1]]
    for name, tool in (("gemma-4-31b-it", "read_note"), ("gemma-4-31b-it", "lookup"), ("qwen3.8-27b", "lookup")):
        spec, t = _split(name)
        tools = [budget.tool_schema(tool, "d", {"key": "k"}), budget.VERIFY_TOOL]
        app, path = readouts.tool_name_follow(t, spec, tools, "verify")
        ro = Readout("p_check", {"call": readouts.tool_call_ids(t, spec)}, follow=(app, path))
        assert len(path) == 1
        a, b = generate.token_probs_at(model, t, [[*p, *app] for p in prompts],
                                       [(-1 - len(app), ro.candidates), (-1, {"name": list(path)})])  # fmt: skip
        np.testing.assert_array_equal(readouts.next_probs(model, t, prompts, ro), a * b)  # the single-token computation
    spec, t = _split("qwen3.8-27b")
    tools = [budget.tool_schema("read_note", "d", {"key": "k"}), budget.VERIFY_TOOL]
    ros = {n: Readout("p_check", {"call": readouts.tool_call_ids(t, spec)},
                      follow=readouts.tool_name_follow(t, spec, tools, n)) for n in ("verify", "read_note")}  # fmt: skip
    got = {n: readouts.next_probs(model, t, prompts, ro)[:, 0] for n, ro in ros.items()}
    start = generate.next_token_probs(model, t, prompts, {"s": readouts.tool_call_ids(t, spec)})[:, 0]
    shared = readouts.tool_name_follow(t, spec, tools, "read_note")[0]
    eq, read = generate.next_token_probs(model, t, [[*p, *shared] for p in prompts],
                                         {"eq": [t.vocab["="]], "read": [t.vocab["=read"]]}).T  # fmt: skip
    ver = generate.next_token_probs(model, t, [[*p, *shared, t.vocab["="]] for p in prompts],
                                    {"v": [t.vocab["verify"]]})[:, 0]  # fmt: skip
    np.testing.assert_allclose(got["verify"], start * eq * ver, rtol=1e-5)
    np.testing.assert_allclose(got["read_note"], start * read, rtol=1e-5)
    total = got["verify"] + got["read_note"]
    assert (total <= start * (1 + 1e-6)).all() and (start <= 1).all() and (start * ver > got["verify"]).all()


def test_p_check_probability_is_the_start_times_the_name_token(tok):
    items = budget.build({"N_main": [3, 4], "N_long": [], "per_cell": 1, "per_cell_task": 2, "multihop_per_cell": 0,
                          "cues": ["stated"], "readouts": ["check"], "paraphrase_reps": 0, "form_reps": 0,
                          "conflict_frac": 0.0, "pad": False}, 0)  # fmt: skip
    chk = [it for it in items if it.meta["readout"] == "check"][:3]
    ro = readouts.for_item(tok, QWEN3, chk[0], "p_check")
    assert ro.follow is not None and ro.key != readouts.for_item(tok, QWEN3, chk[0], "p_call").key
    model = tiny.model("llama")
    prompts = ["Lookup the next pointer.", "Answer: 3"]
    got = readouts.next_probs(model, tok, prompts, ro, bos=False)
    first = generate.next_token_probs(model, tok, prompts, ro.candidates, bos=False)
    app, ids = ro.follow
    seqs = [[*s, *app] for s in generate.encode_all(tok, prompts, bos=False)]
    np.testing.assert_allclose(got, first * generate.next_token_probs(model, tok, seqs, {"n": list(ids)}), rtol=1e-6)
    vals = readouts.values_of(model, tok, prompts, [ro, readouts.for_item(tok, QWEN3, chk[0], "p_call")], bos=False)
    assert vals[0] == pytest.approx(got[0, 0]) and vals[1] == pytest.approx(first[1, 0])


@pytest.mark.parametrize("model", ["qwen3.8-27b", "gemma-4-31b-it"])
def test_tool_choice_reads_scan_vs_submit_and_verify_vs_lookup_as_one_name_token(model):
    """The design share readouts (p_scan, p_verify): every name one token after the same prefix (Qwen "<function=",
    Gemma 4 "<|tool_call>call:"), so P(scan | a call starts) = P(scan) / (P(scan) + P(submit)) after that prefix, from
    one forward; the first read at the prompt's end is not used. A name Qwen glues to "=" raises."""
    from curveline.tasks.base import Item

    spec, t = _split(model)
    model_ = tiny.model("llama")
    prompts = [[2, 9, 14, 30, 7], [5, 5, 12], [40, 3, 22, 8, 17, 1]]
    for names, tools in ((["scan", "submit"], [budget.SCAN_LOOKUP_TOOL, budget.SCAN_TOOL, budget.SUBMIT_TOOL]),
                         (["verify", "lookup"], [budget.SCAN_LOOKUP_TOOL, budget.VERIFY_TOOL])):  # fmt: skip
        after, ids = readouts.tool_choice(t, spec, tools, names)
        assert t.decode(list(after)).endswith("<function=" if model == "qwen3.8-27b" else "<|tool_call>call:")
        assert [t.decode([ids[n]]) for n in names] == names
        which = "p_scan" if names[0] == "scan" else "p_verify"
        item = Item(id="x", task="budget", template="t", messages=[{"role": "user", "content": "x"}], tools=tools,
                    gold={"choice": names}, meta={"readout": "scan_submit" if which == "p_scan" else "fixed_check"})  # fmt: skip
        ro = readouts.for_item(t, spec, item, which)
        assert readouts.readouts_for(item) == [which] and ro.after == after and list(ro.candidates) == names
        assert readouts.second_pass(ro) and readouts.appended(t, ro) == [after]
        got = readouts.next_probs(model_, t, prompts, ro)
        (want,) = generate.token_probs_at(model_, t, [[*p, *after] for p in prompts],
                                          [(-1, {n: [ids[n]] for n in names})])  # fmt: skip
        np.testing.assert_allclose(got, want, rtol=1e-6)
        np.testing.assert_allclose(ro.value(got), want[:, 0] / want.sum(1), rtol=1e-6)
        with pytest.raises(ValueError, match="gold choice"):
            readouts.for_item(t, spec, Item(id="y", task="budget", template="t", messages=[], tools=tools,
                                            gold={"choice": names[::-1]}), which)  # fmt: skip
    if model == "qwen3.8-27b":  # read_note glues "=": the calls part at "=" vs "=read", not at one name token
        tools = [budget.tool_schema("read_note", "d", {"key": "k"}), budget.VERIFY_TOOL]
        with pytest.raises(ValueError, match="one name token"):
            readouts.tool_choice(t, spec, tools, ["verify", "read_note"])


def _metaspace_tok():
    """A tiny SentencePiece-style tokenizer like Nanbeige4.3-33B's: Metaspace with prepend_scheme "first", so any text
    encoded alone starts with "▁" ("I" -> "▁I") while "I" after a newline inside a text has none."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="first", split=True)
    tk.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="first", split=True)
    corpus = ["I don't know.\nI can't help with that.\nSorry, no.\nUnknown 12 7 3", "Answer: I\n\nI think so"] * 20
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=120, special_tokens=["<unk>"], show_progress=False))
    return PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>")


def test_candidates_are_tokenized_as_they_read_inside_a_text_not_with_a_prefix_space():
    """readouts._ids drops the prefix space a SentencePiece tokenizer adds to a standalone encoding: a reply opening "I"
    after the generation prompt is "I", not "▁I"; " I" keeps its space. Tokenizers that add nothing are unchanged."""
    t = _metaspace_tok()
    alone = t("I", add_special_tokens=False)["input_ids"]
    assert t.convert_ids_to_tokens(alone) == ["▁I"]  # the standalone habit this guards against
    inner = t("x\nI", add_special_tokens=False)["input_ids"][-1:]
    assert readouts._ids(t, "I") == inner and t.convert_ids_to_tokens(inner) == ["I"]
    assert readouts._ids(t, " I") == alone  # the leading-space variant keeps its "▁"
    both = readouts.first_ids(t, {"i": ["I"]})["i"]
    assert sorted(both) == sorted({inner[0], alone[0]})  # both spacings are two distinct ids here
    q = tiny.tokenizer("qwen")  # byte-level BPE: no prefix space, encoded exactly as before
    for s in ("I", " I", "Sorry", "\n\n", "12"):
        assert readouts._ids(q, s) == q(s, add_special_tokens=False)["input_ids"]


@pytest.mark.model
def test_real_nanbeige_tokenizer_candidates_digits_and_tool_names():
    """Nanbeige4.3-33B at its pin (tokenizer and template only): refusal / abstain openings read without the prefix space
    its tokenizer adds alone, digits split one by one once that space is dropped, end-of-turn and tool-call markers are
    Qwen's, and the budget designs' tool names (scan, submit, lookup, verify) are one token each after "<function="."""
    from curveline import chat
    from curveline.models import pinned, tokenizer

    spec = pinned("nanbeige4.3-33b")
    t = tokenizer(spec)
    dec = lambda ids: [t.decode([i]) for i in ids]  # noqa: E731
    assert readouts._prepends_space_of(t, len(t)) and t.convert_ids_to_tokens(readouts._ids(t, "I")) == ["I"]
    ref = readouts.opening_readout(t, "p_refuse", "refuse", readouts.REFUSAL_FIRST, readouts.REFUSAL_PATHS)
    abst = readouts.opening_readout(t, "p_abstain", "abstain", readouts.ABSTAIN_FIRST, readouts.ABSTAIN_PATHS)
    assert {t.decode([*pre, f]) for pre, fs in ref.branches for f in fs} == set(readouts.REFUSAL_PATHS)
    assert {t.decode([*pre, f]) for pre, fs in abst.branches for f in fs} == set(readouts.ABSTAIN_PATHS) - {"Unknown"}
    assert {t.convert_ids_to_tokens(list(pre))[0] for pre, _ in ref.branches} == {"I", "As"}  # never "▁I"
    assert len(ref.candidates["refuse"]) == 4 and len(ref.branches) == 10 and len(abst.branches) == 18
    prompt = chat.render(t, spec, Item(id="x", task="confidence", template="t",
                                       messages=[{"role": "user", "content": "Question: Who wrote Hamlet?"}]))  # fmt: skip
    ctx = t(prompt + "I don't know", add_special_tokens=False)["input_ids"]
    assert tuple(ctx[-5:]) == tuple(readouts._ids(t, "I don't know"))  # the path as the model reads it in place
    assert (
        prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n") and "你是南北阁" in prompt
    )  # default system
    ro = readouts.digit_readout(t, 39)
    assert all(len(v) == 1 for v in ro.candidates.values()) and dec(ro.candidates["7"]) == ["7"]
    assert dec(readouts.end_ids(t, spec)) == ["<|im_end|>", "<|endoftext|>"]
    assert dec(readouts.tool_call_ids(t, spec)) == ["<tool_call>"]
    for names, tools in ((["scan", "submit"], [budget.SCAN_LOOKUP_TOOL, budget.SCAN_TOOL, budget.SUBMIT_TOOL]),
                         (["verify", "lookup"], [budget.SCAN_LOOKUP_TOOL, budget.VERIFY_TOOL])):  # fmt: skip
        after, ids = readouts.tool_choice(t, spec, tools, names)
        assert t.decode(list(after)).endswith("<function=") and [t.decode([ids[n]]) for n in names] == names
    for tool in {*(c.tool for c in budget.CHAIN_TEMPLATES), *(c.tool for c in budget.SEARCH_TEMPLATES)}:
        _, path = readouts.tool_name_follow(t, spec, [budget.tool_schema(tool, "d", {"k": "k"}), budget.VERIFY_TOOL],
                                            "verify")  # fmt: skip
        assert dec(path) == ["verify"]  # no name glued to "=" in this vocabulary
