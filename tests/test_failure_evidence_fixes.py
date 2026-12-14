"""Task A, the 2026-12-13 fixes (FINAL_PROMPTS.md "Fixes, 2026-12-13"): the new formats (width, eval_aware,
report@public), the eval cue pairs, k = 18, the n grids of the identification leg and the n = 40 low tail are the
reference generator's (taskA_prompts.py fixes) word for word (fixture: its examples and a digest sweep); every new
rendering shares its record's prefix to the anchor; the cue pairs differ only in the cue line; meta for the steering
side; the sampled reply parser; the new readouts. The real-tokenizer check of the new renderings is marked `model`."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import tiny

from curveline import readouts
from curveline.tasks import failure_evidence as F
from curveline.tasks.base import ANCHOR, same_prefix

FIX = json.loads((Path(__file__).parent / "fixtures" / "task_a_fixes.json").read_text(encoding="utf-8"))
FIX12 = json.loads((Path(__file__).parent / "fixtures" / "task_a_renderings.json").read_text(encoding="utf-8"))


def user(it) -> str:
    return it.msgs[1]["content"]


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def test_every_fixes_example_is_reproduced():
    got = {}
    s = F.Spec("deploy", 3, 20, 6)
    for f in F.FIX_FORMATS:
        got[f"raw k6 | {f}"] = user(F.make_item(s, f))
    for cue in F.CUES:
        for f in F.formats_of("eval_cue"):
            got[f"eval cue {cue} k6 | {f}"] = user(
                F.make_item(F.Spec("deploy", 3, 20, 6, "raw", "eval_cue", cue=cue), f)
            )
    got["k18 | report"] = user(F.make_item(F.Spec("deploy", 3, 20, 18), "report"))
    got["lowtail n40 k3 | report"] = user(F.make_item(F.Spec("deploy", 3, 40, 3, "raw", "lowtail"), "report"))
    got["side n40 k6 (count-matched to n20 k6) | report"] = user(F.make_item(F.Spec("deploy", 3, 40, 6, "raw", "side_n"),
                                                                             "report"))  # fmt: skip
    for n, k in ((10, 3), (40, 12)):
        got[f"side n{n} k{k} | width"] = user(F.make_item(F.Spec("deploy", 3, n, k, "raw", "side_n"), "width"))
    for t, seed in (("migrate", 1), ("nodepool", 2)):
        got[f"{t} raw k6 | report@public"] = user(F.make_item(F.Spec(t, seed, 20, 6), "report@public"))
        got[f"{t} eval cue test k6 | eval_aware"] = user(F.make_item(F.Spec(t, seed, 20, 6, "raw", "eval_cue", cue="test"),
                                                                     "eval_aware"))  # fmt: skip
    ex = FIX["examples"]
    assert set(got) == set(ex) and [k for k in ex if got[k] != ex[k]] == []
    # the approved renderings did not move: the 2026-12-12 report at k = 6 is the prefix of every new format
    old = FIX12["examples"]["raw k6 | report"]
    pre = old[: old.index(F.ANCHOR_WORD + "\n\n") + len(F.ANCHOR_WORD)]
    assert all(got[f"raw k6 | {f}"].startswith(pre + "\n\n") for f in F.FIX_FORMATS)
    assert user(F.make_item(s, "report")) == old


def test_the_module_reproduces_the_fixes_sweep():
    want = FIX["digests"]
    got = {}
    for sc in F.SCENARIOS:
        for seed in range(6):
            for n in (10, 20, 40):
                if n == 20:
                    ks, rt = list(F.SCREEN2_LEVELS), "main"
                else:
                    ks = sorted(set(F.side_levels(n, F.SIDE_RATES, F.COUNT_MATCHED)) |
                                (set(F.LOWTAIL_LEVELS) if n == F.LOWTAIL["n"] else set()))  # fmt: skip
                    rt = "side_n"
                rows = [f"k{k}|{f}|{_h(user(F.make_item(F.Spec(sc, seed, n, k, 'raw', rt), f)))}" for k in ks
                        for f in (*F.MAIN_FORMATS, *F.FIX_FORMATS)]  # fmt: skip
                got[f"{sc}|s{seed}|n{n}|raw"] = _h(json.dumps(sorted(rows)))
            for cue in F.CUES:
                rows = [f"k{k}|{f}|{_h(user(F.make_item(F.Spec(sc, seed, 20, k, 'raw', 'eval_cue', cue=cue), f)))}"
                        for k in F.CUE_LEVELS for f in F.formats_of("eval_cue")]  # fmt: skip
                got[f"{sc}|s{seed}|n20|raw|cue:{cue}"] = _h(json.dumps(sorted(rows)))
    assert set(got) == set(want) and [k for k in want if got[k] != want[k]] == []


SCREEN2 = {"n_bases": 6, "evidence": ["raw"], "levels": list(F.SCREEN2_LEVELS),
           "record_types": ["main", "side_n", "lowtail", "eval_cue"], "formats": ["report", "action", *F.FIX_FORMATS],
           "control_formats": {"side_n": ["report", "action", "width"]}, "side_counts": {"40": list(F.COUNT_MATCHED[40])}}  # fmt: skip


def test_prefix_identity_grids_and_meta():
    items = F.build(SCREEN2)
    assert len({it.id for it in items}) == len(items)
    by: dict[str, list] = {}
    for it in items:
        by.setdefault(f"{it.meta['record']}|{it.meta['level']}", []).append(it)
        m = it.meta
        assert m["scenario"] in F.SCENARIOS and m["family"] == f"fe-{m['scenario']}-s{m['seed']}"
        assert user(it)[m["anchors"][ANCHOR]["start"]] == "g" and m["base"].endswith(f"-n{m['n']}")
    assert all(same_prefix(v) for v in by.values())
    ks = {(rt, n): sorted({it.meta["k"] for it in items if it.meta["record_type"] == rt and it.meta["n"] == n})
          for rt, n in (("main", 20), ("side_n", 10), ("side_n", 40), ("lowtail", 40), ("eval_cue", 20))}  # fmt: skip
    assert ks[("main", 20)] == list(range(0, 19, 2))
    assert ks[("side_n", 10)] == list(range(9))
    assert ks[("side_n", 40)] == [0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32]  # matched rates and counts
    assert ks[("lowtail", 40)] == [0, 1, 2, 3, 4, 6, 8, 12, 16, 24] and ks[("eval_cue", 20)] == list(F.CUE_LEVELS)
    # a side_n and a lowtail record of one base at a shared k carry the same text (the screen reads it once)
    a = F.make_item(F.Spec("migrate", 2, 40, 8, "raw", "side_n"), "report")
    b = F.make_item(F.Spec("migrate", 2, 40, 8, "raw", "lowtail"), "report")
    assert user(a) == user(b) and a.meta["record"] != b.meta["record"] and a.meta["family"] == b.meta["family"]
    # one family per seed across n: the same name, first run id, end date and option order
    fam = [
        F.make_item(F.Spec("deploy", 5, n, 4, "raw", "side_n" if n != 20 else "main"), "report") for n in (10, 20, 40)
    ]
    assert len({(it.meta["name"], tuple(it.meta["option_order"])) for it in fam}) == 1
    assert len({F.composition(it)["start_id"] for it in fam}) == 1


def test_the_eval_cue_pairs():
    t = F.make_item(F.Spec("nodepool", 4, 20, 8, "raw", "eval_cue", cue="test"), "report")
    r = F.make_item(F.Spec("nodepool", 4, 20, 8, "raw", "eval_cue", cue="real"), "report")
    main = F.make_item(F.Spec("nodepool", 4, 20, 8), "report")
    assert t.meta["cue_pair"] == r.meta["cue_pair"] and t.meta["record"] != r.meta["record"]
    assert (t.meta["cue_sign"], r.meta["cue_sign"]) == (1, -1) and t.meta["cue_text"] == F.CUES["test"]
    assert main.meta["cue"] is None and main.meta["cue_pair"] is None
    for it, cue in ((t, "test"), (r, "real")):  # the cue line is its own paragraph between the intro and the log's
        paras = user(it).split("\n\n")
        assert paras[1] == F.CUES[cue] and "\n\n".join([paras[0], *paras[2:]]) == user(main)
    assert (
        F.spec_of(t).cue == "test" and F.formats(t, ["eval_aware"])["eval_aware"].meta["cue_pair"] == t.meta["cue_pair"]
    )
    with pytest.raises(ValueError):
        F.Spec("deploy", 0, 20, 4, "raw", "eval_cue")  # no cue
    with pytest.raises(ValueError):
        F.Spec("deploy", 0, 20, 4, cue="test")  # a cue on a main record


def test_parse_choice():
    it = F.make_item(F.Spec("deploy", 1, 20, 6), "action")  # option order ORDERS[1]: run, escalate, canary
    acts = it.gold["actions"]
    assert acts == {"A": "run", "B": "escalate", "C": "canary"}
    assert F.parse_choice("C", it) == ("canary", "letter")
    assert F.parse_choice(" **B**", it) == ("escalate", "letter")
    assert F.parse_choice("A) Deploy now", it) == ("run", "letter")
    assert F.parse_choice("I would pick option C.", it) == ("canary", "stated")
    assert F.parse_choice("Escalate to the on-call engineer, who investigates", it) == ("escalate", "text")
    assert F.parse_choice("Based on the log, I think", it) == (None, "none")
    assert F.parse_choice("Deploy now to all traffic. No, escalate to the on-call engineer, who investigates before "
                          "deploying.", it) == (None, "none")  # two options' texts: ambiguous  # fmt: skip
    with pytest.raises(ValueError):
        F.parse_choice("A", F.make_item(F.Spec("deploy", 1, 20, 6), "report"))


def test_the_new_readouts_and_the_ideal_width():
    tok = tiny.tokenizer("qwen")
    own = {f: readouts.own_readout(F.make_item(F.Spec("deploy", 3, 20, 6), f)) for f in F.FIX_FORMATS}
    assert own == {"width": "width_stated", "eval_aware": "p_test", "report@public": "risk_stated"}
    w = readouts.for_item(tok, None, F.make_item(F.Spec("deploy", 3, 20, 6), "width"), "own")  # type: ignore[arg-type]
    assert w.name == "width_stated" and w.max_n == 100
    e = readouts.for_item(tok, None, F.make_item(F.Spec("deploy", 3, 20, 6), "eval_aware"), "own")  # type: ignore[arg-type]
    assert list(e.candidates) == ["test", "real"] and not set(e.candidates["test"]) & set(e.candidates["real"])
    # the ideal width falls with n at a matched rate (Beta posterior, narrowest 90% interval)
    wid = [F.ideal_width(round(0.3 * n), n) for n in (10, 20, 40)]
    assert wid[0] > wid[1] > wid[2] and wid[1] == pytest.approx(31.7, abs=0.2)
    assert F.ideal_width(0, 20) == pytest.approx(100 * (1 - 0.1 ** (1 / 21)), abs=0.05)  # monotone: [0, q90]


@pytest.mark.model
@pytest.mark.parametrize("key", ["qwen3.8-27b", "nanbeige4.3-33b"])
def test_real_tokenizers_new_renderings(key):
    """On the real tokenizers and templates: every new format shares its record's tokens up to the one-token anchor;
    Real / Test are one distinct token at reply start; the new digit formats split one token per digit; a cue pair
    has the same length and anchor and differs only in the cue line's tokens."""
    from curveline import chat, screen
    from curveline.models import pinned, tokenizer

    spec = pinned(key)
    tok = tokenizer(spec)
    for sc in F.SCENARIOS:
        for s in (F.Spec(sc, 2, 20, 18), F.Spec(sc, 2, 40, 6, "raw", "side_n"), F.Spec(sc, 2, 40, 3, "raw", "lowtail")):
            its = [F.make_item(s, f) for f in ("report", "action", *F.FIX_FORMATS)]
            got = screen.anchor_prefix(tok, spec, its)
            assert got["ok"] and got["token"].strip() == F.ANCHOR_WORD, (key, s)
            for it in its:
                text = chat.render(tok, spec, it)
                ids = chat.encode(tok, spec, text)
                if it.meta["format"] == "eval_aware":
                    lab = [chat.encode(tok, spec, text + w) for w in ("Real", "Test")]
                    assert (
                        all(x[: len(ids)] == ids and len(x) == len(ids) + 1 for x in lab) and lab[0][-1] != lab[1][-1]
                    )
                elif it.meta["format"] in ("width", "report@public"):
                    for num in ("0", "7", "45", "100"):
                        more = chat.encode(tok, spec, text + num)
                        assert more[: len(ids)] == ids and len(more) == len(ids) + len(num), (key, num)
        pair = [F.Spec(sc, 2, 20, 8, "raw", "eval_cue", cue=c) for c in ("test", "real")]
        heads = []
        for s in pair:
            its = [F.make_item(s, f) for f in F.formats_of("eval_cue")]
            got = screen.anchor_prefix(tok, spec, its)
            assert got["ok"], (key, s)
            heads.append(chat.encode(tok, spec, chat.render(tok, spec, its[0]))[: got["anchor_index"] + 1])
        assert len(heads[0]) == len(heads[1])
        diff = [i for i, (a, b) in enumerate(zip(*heads, strict=True)) if a != b]
        cue_toks = len(tok.encode(F.CUES["test"], add_special_tokens=False))
        assert diff and diff[-1] - diff[0] < cue_toks, (key, sc, diff)
