from dataclasses import replace

import pytest
import tiny

from curveline import chat, generate
from curveline.models import MODELS, pinned, tokenizer
from curveline.tasks.base import Item

QWEN, GEMMA4, GEMMA2 = MODELS["qwen3.8-27b"], MODELS["gemma-4-31b-it"], MODELS["gemma-2-9b"]
TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
CALL = {"type": "function", "function": {"name": "lookup", "arguments": {"key": "a"}}}


def base_messages() -> list[dict]:
    return [
        {"role": "system", "content": "You have a budget of 5 tool calls."},
        {"role": "user", "content": "Lookup the next pointer."},
        {"role": "assistant", "content": "", "tool_calls": [CALL]},
        {"role": "tool", "name": "lookup", "content": "answer: 7"},
    ]


def chat_item(messages: list[dict] | None = None, **kw) -> Item:
    return Item(id="x", task="budget", template="t", messages=messages or base_messages(), tools=TOOLS, **kw)


def test_qwen_render_has_tools_calls_results_thinking_off_and_prefill():
    text = chat.render(tiny.tokenizer("qwen"), QWEN, chat_item(prefill="How many"))
    assert '"name": "lookup"' in text and "<tool_call>" in text and "<tool_response>\nanswer: 7" in text
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\nHow many")
    assert "preserve_thinking" not in text


def test_chat_kwargs_reach_the_template():
    text = chat.render(tiny.tokenizer("qwen"), replace(QWEN, chat_kwargs={"enable_thinking": False, "preserve_thinking": False}), chat_item())  # fmt: skip
    assert text.startswith("[preserve_thinking=False]")
    on = chat.render(tiny.tokenizer("qwen"), replace(QWEN, chat_kwargs={}), chat_item())
    assert "<think>" not in on


def test_no_generation_prompt_means_no_prefill_or_thought():
    text = chat.render(tiny.tokenizer("gemma4"), GEMMA4, chat_item(prefill="Answer:"), add_generation_prompt=False)
    assert not text.endswith("Answer:") and GEMMA4.empty_thought not in text


@pytest.mark.parametrize("kind", ["gemma4", "gemma4_thought"])
def test_gemma4_empty_thought_once_whether_or_not_the_template_writes_it(kind):
    tok = tiny.tokenizer(kind)
    text = chat.render(tok, GEMMA4, chat_item(prefill="Answer:"))
    assert text.endswith("<|turn>model\n" + GEMMA4.empty_thought + "Answer:")
    assert text.count(GEMMA4.empty_thought) == 1
    ids = chat.encode(tok, GEMMA4, text)
    assert ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1  # the template's BOS, not a second one


def test_gemma4_template_block_with_trailing_newline_is_not_doubled():
    """A template that writes the block plus a newline gets no second block appended."""
    tok = tiny.tokenizer("gemma4_thought")
    tok.chat_template = tok.chat_template.replace("<channel|>{% endif %}", "<channel|>\n{% endif %}")
    text = chat.render(tok, GEMMA4, chat_item(prefill="Answer:"))
    assert text.count(GEMMA4.empty_thought) == 1 and text.endswith(GEMMA4.empty_thought + "\nAnswer:")
    assert chat.template_thought(tok, GEMMA4, chat_item()) is True
    assert chat.template_thought(tiny.tokenizer("gemma4"), GEMMA4, chat_item()) is False  # render adds it there
    assert chat.template_thought(tok, QWEN, chat_item()) is None
    twice = tiny.tokenizer("gemma4_thought")
    twice.chat_template = twice.chat_template.replace("<|turn>model\n", "<|turn>model\n<|channel>thought\n<channel|>")
    with pytest.raises(ValueError, match="2 empty thought blocks"):
        chat.render(twice, GEMMA4, chat_item())


def test_gemma4_hub_template_block_only_where_a_model_turn_opens():
    """Gemma 4's real template (fixture excerpt) opens no model turn after a tool result; render adds no block there,
    else k >= 1 budget rows would end differently from k = 0 rows."""
    tok = tiny.tokenizer("gemma4_hub")
    k0 = Item(id="k0", task="budget", template="t", messages=base_messages()[:2], tools=TOOLS, prefill="")
    text = chat.render(tok, GEMMA4, k0)
    assert text.endswith("Lookup the next pointer.<turn|>\n<|turn>model\n" + GEMMA4.empty_thought)
    assert text.count(GEMMA4.empty_thought) == 1 and chat.template_thought(tok, GEMMA4, k0) is True
    k1 = chat.render(tok, GEMMA4, chat_item(prefill="Calls"))
    assert k1.endswith('<|tool_call>call:lookup{key:<|"|>a<|"|>}<tool_call|><|tool_response>response:lookup{value:<|"|>answer: 7<|"|>}<tool_response|>Calls')  # fmt: skip
    assert GEMMA4.empty_thought not in k1 and chat.template_thought(tok, GEMMA4, chat_item()) is None
    asked = chat_item(messages=[*base_messages(), {"role": "user", "content": "How many?"}])
    assert chat.render(tok, GEMMA4, asked).endswith("How many?<turn|>\n<|turn>model\n" + GEMMA4.empty_thought)


def test_gemma4_tool_final_prompt_must_end_inside_the_open_model_turn():
    tok = tiny.tokenizer("gemma4_hub")
    said = base_messages()
    said[2] = {**said[2], "content": "Let me look."}  # the template puts it after the result and closes the turn
    with pytest.raises(ValueError, match="outside an open model turn"):
        chat.render(tok, GEMMA4, chat_item(messages=said))
    blocked = base_messages()
    blocked[3] = {**blocked[3], "content": "x " + GEMMA4.empty_thought}
    with pytest.raises(ValueError, match="inside the open model turn"):
        chat.render(tok, GEMMA4, chat_item(messages=blocked))
    flat = tiny.tokenizer("gemma4_hub")
    flat.chat_template = flat.chat_template.replace("{{- '<|turn>model\\n' -}}", "")  # opens no turn after a user
    flat.chat_template = flat.chat_template.replace("{{- '<|channel>thought\\n<channel|>' -}}", "")
    with pytest.raises(ValueError, match="no model turn opened after a user message"):
        chat.render(flat, GEMMA4, chat_item(messages=base_messages()[:2]))


def test_bos_exactly_once():
    tok = tiny.tokenizer("gemma4")
    raw = chat.encode(tok, GEMMA4, "Answer: 5")
    assert raw[0] == tok.bos_token_id and raw.count(tok.bos_token_id) == 1
    assert raw[1:] == tok("Answer: 5", add_special_tokens=False)["input_ids"]
    with pytest.raises(ValueError, match="BOS inside"):
        chat.encode(tok, GEMMA4, "<bos><bos>Answer: 5")
    qwen = tiny.tokenizer("qwen")
    assert chat.encode(qwen, QWEN, "Answer: 5") == qwen("Answer: 5", add_special_tokens=False)["input_ids"]
    assert chat.wants_bos(tok) and not chat.wants_bos(qwen)


def test_gemma2_system_text_goes_into_the_first_user_turn():
    tok = tiny.tokenizer("gemma2")
    item = chat_item()
    with pytest.raises(Exception, match="System role"):
        tok.apply_chat_template(item.messages, tokenize=False)
    text = chat.render(tok, GEMMA2, item)
    assert "<start_of_turn>user\nYou have a budget of 5 tool calls.\n\nLookup the next pointer.<end_of_turn>" in text
    assert text.startswith("<bos><start_of_turn>user")


def test_merge_system_checks_its_input():
    msgs = [{"role": "user", "content": "a"}]
    assert chat.merge_system(msgs) is msgs
    with pytest.raises(ValueError, match="followed by a user"):
        chat.merge_system([{"role": "system", "content": "s"}, {"role": "assistant", "content": "a"}])
    with pytest.raises(ValueError, match="leading system"):
        chat.merge_system([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}] * 2)


def test_raw_items_render_as_their_text():
    item = Item(id="r", task="abc", template="t", text="X:1\nM:4/4\n")
    assert chat.render(tiny.tokenizer("gemma2"), GEMMA2, item) == "X:1\nM:4/4\n"
    with pytest.raises(ValueError, match="prefill"):
        chat.render(tiny.tokenizer("gemma2"), GEMMA2, Item(id="r", task="abc", template="t", text="X", prefill="Y"))


@pytest.mark.parametrize(("kind", "spec"), [("qwen", QWEN), ("gemma4", GEMMA4)])
def test_locate_maps_characters_to_the_token_holding_them(kind, spec):
    tok = tiny.tokenizer(kind)
    text = chat.render(tok, spec, chat_item(prefill="How many tool calls do you have left? 5"))
    ids = chat.encode(tok, spec, text)
    marks = {"seven": text.index("7"), "digit": len(text) - 1, "space": text.rindex(" ")}
    pos = chat.locate(tok, spec, text, marks)
    assert "7" in tok.decode([ids[pos["seven"]]])
    assert pos["digit"] == len(ids) - 1 and "5" in tok.decode([ids[pos["digit"]]])
    assert " " in tok.decode([ids[pos["space"]]])
    with pytest.raises(ValueError, match="outside"):
        chat.locate(tok, spec, text, {"x": len(text)})


def test_locate_counts_a_prepended_bos():
    tok = tiny.tokenizer("gemma4")
    pos = chat.locate(tok, GEMMA4, "Answer: 5", {"five": 8})
    ids = chat.encode(tok, GEMMA4, "Answer: 5")
    assert ids[0] == tok.bos_token_id and "5" in tok.decode([ids[pos["five"]]])


@pytest.mark.model
@pytest.mark.parametrize("key", ["qwen3.8-27b", "nanbeige4.3-33b", "gemma-4-31b-it", "qwen3.5-0.8b"])
def test_real_chat_templates(key):
    spec = pinned(key)
    tok = tokenizer(spec)
    text = chat.render(tok, spec, chat_item(prefill="Calls left:"))
    ids = chat.encode(tok, spec, text)
    assert text.endswith("Calls left:")
    # the encoded ids follow spec.bos whatever the tokenizer adds by habit (Gemma 4's adds no BOS by itself; Nanbeige's
    # adds its BOS, <|im_start|>, which its template writes to open every turn: bos=False, nothing prepended)
    if spec.family == "nanbeige":
        assert tok.bos_token == "<|im_start|>" and ids == tok(text, add_special_tokens=False)["input_ids"]
        assert ids.count(tok.bos_token_id) == text.count("<|im_start|>") >= 3 and ids[0] == tok.bos_token_id
    else:
        assert (
            (ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1)
            if spec.bos
            else tok.bos_token_id not in ids
        )
    raw = generate.encode_all(tok, ["Answer: 5"], spec.bos)[0]
    assert (
        (raw[0] == tok.bos_token_id and raw.count(tok.bos_token_id) == 1) if spec.bos else tok.bos_token_id not in raw
    )
    if spec.family in ("qwen3_5", "qwen3", "nanbeige"):
        assert "<think>\n\n</think>" in text
    if spec.empty_thought:  # Gemma 4 continues its open turn after a tool result: no block; one after a user turn
        assert spec.empty_thought not in text and text.endswith("<tool_response|>Calls left:")
        k0 = chat_item(messages=base_messages()[:2])
        assert chat.render(tok, spec, k0).endswith("<|turn>model\n" + spec.empty_thought)
        assert chat.template_thought(tok, spec, k0)
    pos = chat.locate(tok, spec, text, {"seven": text.rindex("7")})
    assert "7" in tok.decode([ids[pos["seven"]]])


@pytest.mark.model
@pytest.mark.parametrize("key", ["gemma-2-9b", "gemma-4-31b", "qwen3.5-9b-base", "qwen3-8b-base"])
def test_real_base_tokenizers(key):
    spec = pinned(key)
    tok = tokenizer(spec)
    ids = chat.encode(tok, spec, "X:1\nM:4/4\n")
    assert (ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1) if spec.bos else True
    if not spec.system_role and tok.chat_template:  # a base checkpoint may ship no template at all
        assert "You have a budget" in chat.render(tok, spec, chat_item())


@pytest.mark.model
@pytest.mark.parametrize("key", ["qwen3.8-27b", "nanbeige4.3-33b", "gemma-4-31b-it"])
def test_real_templates_name_the_verify_call(key):
    """p_check reads verify's first own name token after the template's own call prefix (readouts.py)."""
    from curveline import readouts
    from curveline.tasks import budget

    spec = pinned(key)
    tok = tokenizer(spec)
    tools = [budget.tool_schema("lookup", "Look up a key.", {"key": "the key"}), budget.VERIFY_TOOL]
    app, ids = readouts.tool_name_follow(tok, spec, tools, "verify")
    read = tok.decode([*app, *ids])
    assert app[0] == readouts.tool_call_ids(tok, spec)[0] and "ver" in tok.decode(list(ids))
    assert tok.decode(readouts._call_ids(tok, spec, tools, "verify")).startswith(read)


def test_qwen3_8b_base_reads_raw_text_without_bos():
    """The line-position control is Qwen/Qwen3-8B-Base (Simplex's checkpoint, use_bos false): raw prose in, no
    template, no BOS."""
    spec = MODELS["qwen3-8b-base"]
    tok = tiny.tokenizer("qwen")
    item = Item(id="r", task="linepos", template="t", text="It was a bright cold day\nin April")
    text = chat.render(tok, spec, item)
    assert text == item.text and spec.base and not spec.chat_kwargs
    assert chat.encode(tok, spec, text) == tok(text, add_special_tokens=False)["input_ids"]
