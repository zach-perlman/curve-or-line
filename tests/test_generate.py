import numpy as np
import pytest
import tiny
import torch

from curveline import chat, hooks
from curveline.generate import encode_all, generate, next_token_probs
from curveline.hooks import Edit
from curveline.models import MODELS

FAMILIES = ["qwen3_5", "gemma4", "llama", "gemma2"]
GEMMA4 = MODELS["gemma-4-31b-it"]
PROMPTS = ["How many tool calls do you have left?", "The capital of France is", "List the planets: Mercury,"]


def identity(h: torch.Tensor) -> torch.Tensor:
    return h


def replace_with(seed: int):
    target = torch.randn(32, generator=torch.Generator().manual_seed(seed)) * 4

    def fn(h: torch.Tensor) -> torch.Tensor:
        return target.expand_as(h).clone()

    return fn


@pytest.mark.parametrize("family", FAMILIES)
def test_identity_edits_leave_greedy_generation_unchanged(family):
    model, tok = tiny.model(family), tiny.tokenizer("gemma4")
    clean = generate(model, tok, PROMPTS, max_new_tokens=6, bs=2, bos=True)
    same = generate(model, tok, PROMPTS, max_new_tokens=6, bs=2, edits_for=lambda rows: [Edit(1, identity)], bos=True)
    assert same == clean
    assert [len(o) for o in clean] == [1, 1, 1]


@pytest.mark.parametrize("family", FAMILIES)
def test_edits_stay_on_for_generated_positions(family):
    """An edit from the last prompt token on sees one position per row at every forward: prefill and each step."""
    model, tok = tiny.model(family), tiny.tokenizer("gemma4")
    seen = []

    def fn(h: torch.Tensor) -> torch.Tensor:
        seen.append(h.shape[0])
        return h

    generate(model, tok, PROMPTS[:2], max_new_tokens=5, edits_for=lambda rows: [Edit(0, fn, start=-1)], bos=True)
    assert seen == [2] * 5  # prefill (the last prompt position) + 4 decode steps, both rows


def test_steering_changes_generations_and_only_the_edited_rows():
    model, tok = tiny.model("llama"), tiny.tokenizer("gemma4")
    clean = generate(model, tok, PROMPTS, max_new_tokens=8, bos=True)
    rows_seen = []

    def edits_for(rows):
        rows_seen.append(rows.tolist())
        return [Edit(1, replace_with(3), rows=torch.tensor([1]))]

    steered = generate(model, tok, PROMPTS, max_new_tokens=8, bs=3, edits_for=edits_for, bos=True)
    assert rows_seen == [[0, 1, 2]]
    assert steered[0] == clean[0] and steered[2] == clean[2]
    assert steered[1] != clean[1]


def test_sampling_is_seeded_and_rows_repeat_n_times():
    model, tok = tiny.model("llama"), tiny.tokenizer("gemma4")
    rows_seen = []

    def edits_for(rows):
        rows_seen.append(rows.tolist())
        return []

    a = generate(
        model, tok, PROMPTS[:2], max_new_tokens=5, temperature=1.0, n=3, seed=7, bs=4, edits_for=edits_for, bos=True
    )
    b = generate(model, tok, PROMPTS[:2], max_new_tokens=5, temperature=1.0, n=3, seed=7, bs=4, bos=True)
    assert a == b
    assert [len(x) for x in a] == [3, 3]
    assert rows_seen == [[0, 0, 0, 1], [1, 1]]
    with pytest.raises(ValueError, match="temperature"):
        generate(model, tok, PROMPTS, max_new_tokens=2, n=2, bos=True)


def test_stop_strings_are_cut():
    model, tok = tiny.model("llama"), tiny.tokenizer("gemma4")
    (full,) = generate(model, tok, PROMPTS[:1], max_new_tokens=12, bos=True)[0:1]
    text = full[0]
    assert len(text) > 2
    stop = text[2:4]
    (cut,) = generate(model, tok, PROMPTS[:1], max_new_tokens=12, stop=[stop], bos=True)[0]
    assert cut == text[: text.find(stop)]


def test_strings_follow_spec_bos_not_the_tokenizers_habit():
    """Strings cannot take their BOS from the tokenizer's habit (chat.wants_bos): the Hub Gemma 4 tokenizer adds
    none, so Gemma 4 text prompts would reach the model without the BOS it needs (spec.bos). Text needs bos=."""
    gem, qwen, bare = tiny.tokenizer("gemma4"), tiny.tokenizer("qwen"), tiny.tokenizer("gemma4_nobos")
    assert not chat.wants_bos(bare)  # the HEAD Gemma 4 habit
    for t in (gem, bare):
        (g,) = encode_all(t, ["Answer: 5"], True)
        assert g[0] == t.bos_token_id and g.count(t.bos_token_id) == 1 and g == chat.encode(t, GEMMA4, "Answer: 5")
    (q,) = encode_all(qwen, ["Answer: 5"], False)
    assert q == qwen("Answer: 5", add_special_tokens=False)["input_ids"]
    with pytest.raises(ValueError, match="bos="):
        encode_all(bare, ["Answer: 5"])
    model = tiny.model("gemma4")
    ids = chat.encode(bare, GEMMA4, "Answer: 5")
    np.testing.assert_array_equal(next_token_probs(model, bare, ["Answer: 5"], {"a": [5]}, bos=True),
                                  next_token_probs(model, bare, [ids], {"a": [5]}))  # fmt: skip
    assert generate(model, bare, ["Answer: 5"], max_new_tokens=3, bos=True) == generate(
        model, bare, [ids], max_new_tokens=3
    )
    assert encode_all(gem, [[5, 6, 7]]) == [[5, 6, 7]]  # ids pass through, no bos needed


@pytest.mark.parametrize("family", FAMILIES)
def test_next_token_probs_match_the_softmax_and_do_not_depend_on_batching(family):
    model, tok = tiny.model(family), tiny.tokenizer("gemma4")
    cands = {"a": [30, 31, 31], "b": [40], "all": list(range(tiny.VOCAB))}
    p8 = next_token_probs(model, tok, PROMPTS, cands, bos=True)
    p1 = next_token_probs(model, tok, PROMPTS, cands, bs=1, bos=True)
    assert p8.shape == (3, 3)
    assert np.allclose(p8, p1, atol=1e-5)
    assert np.allclose(p8[:, 2], 1.0, atol=1e-5)
    ids, mask = hooks.pad_left(encode_all(tok, PROMPTS[:1], bos=True), 0)
    probs = hooks.forward(model, ids, mask).logits.softmax(-1)[0]
    assert np.isclose(p8[0, 0], float(probs[30] + probs[31]), atol=1e-6)


def test_next_token_probs_with_edits_over_the_batch_or_per_chunk():
    model, tok = tiny.model("gemma2"), tiny.tokenizer("gemma4")
    cands = {"a": [30], "b": [40]}
    clean = next_token_probs(model, tok, PROMPTS, cands, bs=2, bos=True)
    whole = [Edit(1, replace_with(5), rows=torch.tensor([2]), start=-2)]
    a = next_token_probs(model, tok, PROMPTS, cands, edits=whole, bs=2, bos=True)
    b = next_token_probs(model, tok, PROMPTS, cands, edits=whole, bs=3, bos=True)
    c = next_token_probs(model, tok, PROMPTS, cands, edits=lambda rows: hooks.for_rows(whole, rows), bs=1, bos=True)
    assert np.allclose(a, b, atol=1e-5) and np.allclose(a, c, atol=1e-5)
    assert np.array_equal(a[:2], clean[:2])
    assert not np.allclose(a[2], clean[2])
    with pytest.raises(ValueError, match="empty"):
        next_token_probs(model, tok, PROMPTS, {"none": []}, bos=True)


@pytest.mark.parametrize("family", FAMILIES)
def test_kl_is_zero_without_a_change_and_only_after_the_edit_start(family):
    model = tiny.model(family)
    ids, mask = tiny.batch()
    positions = torch.arange(-6, 0)

    def kl_next(edits: list[Edit]) -> np.ndarray:  # KL(steered || clean) of the next token at `positions`
        clean = hooks.forward(model, ids, mask, logit_pos=positions).logits.log_softmax(-1)
        steered = hooks.forward(model, ids, mask, logit_pos=positions, edits=edits).logits.log_softmax(-1)
        return (steered.exp() * (steered - clean)).sum(-1).clamp_min(0.0).double().numpy()

    assert np.array_equal(kl_next([Edit(1, identity)]), np.zeros((3, 6)))
    kl = kl_next([Edit(1, replace_with(2), start=-3)])
    assert kl.shape == (3, 6)
    assert np.all(kl[:, :3] == 0.0)  # positions before the edit cannot see it (causal)
    assert np.all(kl[:, 3:] > 0.0)


@pytest.mark.parametrize("family", ["gemma2", "gemma4", "gemma4_mm", "qwen3_5_mm"])
def test_a_checkpoints_static_cache_setting_is_overridden(family):
    """A checkpoint's generation_config.cache_implementation "static" / "sliding_window" would crash generate under
    an edit; the cache is forced dynamic, so the output equals the default's."""
    model, tok = tiny.model(family), tiny.tokenizer("gemma4")
    kw = {"max_new_tokens": 4, "edits_for": lambda rows: [Edit(1, identity, start=-1)]}
    clean = generate(model, tok, PROMPTS[:2], **kw, bos=True)
    try:
        for ci in ("static", "sliding_window"):
            model.generation_config.cache_implementation = ci
            assert generate(model, tok, PROMPTS[:2], **kw, bos=True) == clean
    finally:
        model.generation_config.cache_implementation = None


@pytest.mark.parametrize("family", ["llama", "gemma4_mm"])
def test_a_checkpoints_sampling_defaults_are_not_used(family):
    """transformers 5.26 fills every GenerationConfig field left None from model.generation_config, so a checkpoint's
    repetition_penalty / no_repeat_ngram_size / min_p / top_k / suppress_tokens would reach greedy and sampled
    generation (measured on the tiny llama: repetition_penalty 5 and no_repeat_ngram_size 2 change the greedy output).
    Output with such defaults set must equal the output without them, and the checkpoint's config is kept."""
    model, tok = tiny.model(family), tiny.tokenizer("qwen")

    def greedy() -> list[list[str]]:
        return generate(model, tok, PROMPTS[:2], max_new_tokens=12, bos=False)

    def sampled() -> list[list[str]]:
        return generate(model, tok, PROMPTS[:2], max_new_tokens=12, temperature=0.8, n=2, seed=3, bos=False)

    clean = greedy(), sampled()
    own = model.generation_config
    saved = own.to_dict()
    try:
        used = tok(clean[0][0][0], add_special_tokens=False)["input_ids"][0]  # a token of the greedy output
        own.update(
            repetition_penalty=5.0, no_repeat_ngram_size=2, min_p=0.2, top_k=3, top_p=0.5, suppress_tokens=[used]
        )
        assert greedy() == clean[0] and sampled() == clean[1]
        assert model.generation_config is own and own.repetition_penalty == 5.0
    finally:
        for k in ("repetition_penalty", "no_repeat_ngram_size", "min_p", "top_k", "top_p", "suppress_tokens"):
            setattr(own, k, saved.get(k))


def test_card_sampling_knobs_top_k_top_p_and_presence_penalty():
    """top_k 1 (or a tiny top_p) samples the greedy reply; a presence penalty acts on generated tokens only, so a large
    one never repeats a reply token, while prompt tokens stay allowed; none of them without sampling."""
    from curveline.generate import PresencePenalty, generate_ids

    model, tok = tiny.model("llama"), tiny.tokenizer("qwen")
    greedy = generate_ids(model, tok, PROMPTS, max_new_tokens=10, bos=False)
    for top_k, top_p in ((1, 1.0), (0, 1e-6)):
        got = generate_ids(model, tok, PROMPTS, max_new_tokens=10, temperature=1.0, n=2, bos=False, top_k=top_k,
                           top_p=top_p)  # fmt: skip
        assert got == [[g[0], g[0]] for g in greedy]
    out = generate_ids(model, tok, PROMPTS, max_new_tokens=24, temperature=1.0, n=3, seed=1, presence_penalty=1e4,
                       bos=False)  # fmt: skip
    assert all(len(set(s)) == len(s) for row in out for s in row)
    scores = torch.zeros(2, 6)
    got = PresencePenalty(1.5, start=2)(torch.tensor([[1, 2, 3, 3], [4, 4, 5, 0]]), scores)
    assert got[0].tolist() == [0, 0, 0, -1.5, 0, 0] and got[1].tolist() == [-1.5, 0, 0, 0, 0, -1.5]  # not 1, 2, 4
    with pytest.raises(ValueError, match="need temperature"):
        generate_ids(model, tok, PROMPTS, max_new_tokens=2, top_k=20, bos=False)


def _add(seed: int, scale: float):
    v = torch.randn(32, generator=torch.Generator().manual_seed(seed)) * scale

    def fn(h: torch.Tensor) -> torch.Tensor:
        return h + v

    return fn


def _shared_setup(family: str, dtype: torch.dtype = torch.float32):
    """Three prompts x three conditions (none, two additive edits from the last prompt token, as steered generation's
    arms), row-major as descriptive.steered_generation orders them."""
    model, tok = tiny.model(family, dtype), tiny.tokenizer("gemma4")
    fns = [None, _add(11, 3.0), _add(12, -4.0)]
    texts = [p for p in PROMPTS for _ in fns]
    cond = [c for _ in PROMPTS for c in range(len(fns))]

    def edits_for(rows: torch.Tensor) -> list[Edit]:
        out = []
        for c, fn in enumerate(fns):
            js = [j for j, r in enumerate(rows.tolist()) if cond[r] == c]
            if fn is not None and js:
                out.append(Edit(1, fn, rows=torch.tensor(js), start=-1))
        return out

    return model, tok, texts, edits_for


def _first_steps(model, tok, texts, edits_for, *, share: bool, n: int, bs: int):
    """Every model call during generate (batch, input length) and the first decoding forward's next-token log-probs."""
    calls, first = [], []

    def spy(_m, _a, kwargs, out):
        x = kwargs["input_ids"]
        calls.append((x.shape[0], x.shape[1]))
        if kwargs.get("cache") is not None and x.shape[0] == len(texts) * n and not first:
            first.append(out.logits[:, -1].float().log_softmax(-1))

    def spy_plain(_m, _a, kwargs, out):  # the unshared path: generate's first forward is the whole prompt
        x = kwargs["input_ids"]
        calls.append((x.shape[0], x.shape[1]))
        if not first:
            first.append(out.logits[:, -1].float().log_softmax(-1))

    handle = model.register_forward_hook(spy if share else spy_plain, with_kwargs=True)
    try:
        generate(model, tok, texts, max_new_tokens=1, temperature=1.0, n=n, edits_for=edits_for, bs=bs, bos=True,
                 share=share)  # fmt: skip
    finally:
        handle.remove()
    return calls, first[0]


@pytest.mark.parametrize("family", ["qwen3_5", "gemma4", "gemma4_w16", "gemma4_mm", "llama"])
def test_prompt_shared_generation_matches_the_unshared_first_step(family):
    """Prefilling each prompt once and copying its cache to every condition x sample gives every condition the
    unshared path's first-step next-token distribution (fp32: within 1e-4 in log-prob), and prefills each distinct
    prompt once, up to the edited last token."""
    model, tok, texts, edits_for = _shared_setup(family)
    n = 2
    calls, shared = _first_steps(model, tok, texts, edits_for, share=True, n=n, bs=len(texts) * n)
    _, plain = _first_steps(model, tok, texts, edits_for, share=False, n=n, bs=len(texts) * n)
    width = max(len(x) for x in encode_all(tok, PROMPTS, True))
    assert calls[0] == (len(PROMPTS), width - 1)  # the prefill: three distinct prompts, all but the last token
    assert calls[1] == (len(texts) * n, 1)  # then every row from the last prompt token on
    assert float((shared - plain).abs().max()) < 1e-4
    clean, steered = plain[0::6], plain[2::6]  # condition 0 vs 1 of each prompt (rows repeat n = 2 times)
    assert float((clean - steered).abs().max()) > 1e-2  # the edits matter, so the match is not vacuous


@pytest.mark.parametrize("family", ["qwen3_5", "gemma4"])
def test_prompt_shared_generation_bf16_first_step_within_rounding(family):
    model, tok, texts, edits_for = _shared_setup(family, torch.bfloat16)
    _, shared = _first_steps(model, tok, texts, edits_for, share=True, n=1, bs=len(texts))
    _, plain = _first_steps(model, tok, texts, edits_for, share=False, n=1, bs=len(texts))
    tv = 0.5 * (shared.exp() - plain.exp()).abs().sum(-1)  # total variation per row
    assert float(tv.max()) < 0.02


@pytest.mark.parametrize("family", ["qwen3_5", "gemma4"])
@pytest.mark.parametrize("bs", [4, 18])
def test_prompt_shared_sampling_draws_the_same_sequences(family, bs):
    """The shared path draws from the RNG in the same order as the unshared one (same chunks, same shapes), so a
    fixed seed gives the same samples (fp32 here; a draw could only differ where rounding moves it across a token
    boundary). bs 4 splits a prompt's rows across chunks."""
    model, tok, texts, edits_for = _shared_setup(family)
    for seed in (0, 1, 2):
        kw = {"max_new_tokens": 6, "temperature": 1.0, "n": 2, "seed": seed, "edits_for": edits_for, "bs": bs,
              "bos": True}  # fmt: skip
        assert generate(model, tok, texts, share=True, **kw) == generate(model, tok, texts, share=False, **kw)
