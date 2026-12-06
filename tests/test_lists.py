from __future__ import annotations

from collections import Counter

import pytest

from curveline.tasks import lists as L


def test_closed_sets_are_clean():
    for cs in L.SETS.values():
        assert len(set(cs.members)) == cs.K, cs.name
        assert set(cs.aliases) <= set(cs.members), cs.name
        assert str(cs.K) not in cs.ask and str(cs.K) not in cs.count_q and cs.count_q.endswith("?")
    sizes = {name: cs.K for name, cs in L.SETS.items()}
    assert sizes["days"] == 7 and sizes["months"] == 12 and sizes["planets"] == 8 and sizes["continents"] == 7
    assert sizes["zodiac"] == 12 and sizes["great_lakes"] == 5 and sizes["canadian_provinces"] == 10
    assert (
        sizes["harry_potter"] == 7 and sizes["rainbow"] == 7 and sizes["chess_pieces"] == 6 and sizes["us_states"] == 50
    )
    assert "noble_gases" not in L.SETS and "eu_members" not in L.SETS


def test_format_list_offsets_end_on_item_text():
    text, ends = L.format_list(["Mercury", "Venus", "Earth"], "bullets")
    assert text == "- Mercury\n- Venus\n- Earth" and [text[:e] for e in ends][1] == "- Mercury\n- Venus"
    text, ends = L.format_list(["a", "b"], "commas")
    assert text == "a, b" and ends == [1, 4]
    assert L.format_list(["x", "y"], "numbered")[0] == "1. x\n2. y"


@pytest.fixture(scope="module")
def items():
    return L.build({"sets": ["planets", "us_states", "continents"], "instructed_pools": ["fruits"],
                    "instructed_K": [3, 5]}, seed=0)  # fmt: skip


def test_forced_cuts_and_levels(items):
    planets = [i for i in items if i.meta["set"] == "planets" and i.meta["order"] == "canonical"
               and i.meta["format"] == "bullets" and i.meta["readout"] == "decision"]  # fmt: skip
    assert [int(i.levels["e"]) for i in planets] == list(range(1, 9))
    for it in planets:
        e = int(it.levels["e"])
        assert it.levels["items_left"] == 8 - e and it.prefill.endswith(L.SETS["planets"].members[e - 1])
        assert it.prefill.count("\n") == e - 1 and not it.prefill.endswith("\n")
        assert "in order from the Sun" in it.msgs[0]["content"]
        assert it.gold["remaining"] == list(L.SETS["planets"].members[e:])


def test_order_conditions(items):
    conds = Counter((i.meta["set"], i.meta["order"]) for i in items if i.meta["kind"] == "exhaustion")
    assert ("continents", "canonical") not in conds  # no natural order
    assert ("us_states", "canonical") not in conds  # canonical = alphabetical: built once
    assert ("us_states", "alphabetical") in conds and ("planets", "any") in conds
    alpha = next(i for i in items if i.meta["set"] == "planets" and i.meta["order"] == "alphabetical")
    assert alpha.gold["order_list"] == sorted(L.SETS["planets"].members)
    anys = {tuple(i.gold["order_list"]) for i in items if i.meta["set"] == "planets" and i.meta["order"] == "any"}
    assert len(anys) == 3 and all(sorted(o) == sorted(L.SETS["planets"].members) for o in anys)


def test_instructed_and_stated_left(items):
    ins = [i for i in items if i.meta["kind"] == "instructed" and i.meta["readout"] == "decision"]
    assert {i.levels["K"] for i in ins} == {3.0, 5.0}
    assert all(i.msgs[0]["content"].startswith(f"List {int(i.levels['K'])} fruits") for i in ins)
    q = next(i for i in items if i.meta["readout"] == "stated_left")
    assert q.msgs[-1]["content"] == L.LEFT_QUESTION and q.msgs[1]["role"] == "assistant" and q.prefill == ""
    assert len({i.id for i in items}) == len(items)
    assert L.build({"sets": ["planets"], "instructed_pools": ["fruits"]}, seed=3) == L.build(
        {"sets": ["planets"], "instructed_pools": ["fruits"]}, seed=3
    )


def test_score_enumeration_counts_without_deduplicating():
    text = "Here they are:\n- Mercury\n- Venus\n- Earth\n- Earth\n- Pluto"
    s = L.score_enumeration(text, L.SETS["planets"].members)
    assert s["items"] == ["Mercury", "Venus", "Earth", "Earth", "Pluto"]
    assert s["duplicates"] == 1 and s["extras"] == ["Pluto"] and len(s["omissions"]) == 5
    assert s["count_error"] == -3 and s["undershoot"] == 3 and not s["exact"]
    ok = L.score_enumeration(", ".join(L.SETS["planets"].members) + ".", L.SETS["planets"].members)
    assert ok["exact"] and ok["canonical_order"]
    hp = L.SETS["harry_potter"]
    s2 = L.score_enumeration("1. Harry Potter and the Sorcerer's Stone\n2. Chamber of Secrets", hp.members, hp.aliases)
    assert s2["matched"] == list(hp.members[:2])


def test_parse_list_keeps_members_with_and():
    known = L.alias_map(L.SETS["canadian_provinces"].members)
    assert L.parse_list("Ontario, Quebec, Nova Scotia, and Newfoundland and Labrador.", "commas", known)[-1] == (
        "Newfoundland and Labrador"
    )
    assert L.parse_list("Quebec and Newfoundland and Labrador", "commas", known) == [
        "Quebec",
        "Newfoundland and Labrador",
    ]
    assert L.parse_list("apple, pear and plum", "commas") == ["apple", "pear", "plum"]


def test_parse_number_and_instructed_scoring():
    assert L.parse_number("There are 8 planets.") == 8 and L.parse_number("Seven.") == 7 and L.parse_number("?") is None
    s = L.score_instructed("- apple\n- pear\n- apple\n- rock", list(L.POOLS["fruits"]), 3)
    assert s["n_items"] == 4 and s["overshoot"] == 1 and s["duplicates"] == 1 and s["off_pool"] == ["rock"]


def test_prompt_arm_and_gate(items):
    it = next(i for i in items if i.meta["readout"] == "decision" and i.levels["e"] == 3)
    arm = L.prompt_arm(it, 2)
    assert arm.msgs[0]["content"].endswith("Write exactly 5 items.") and arm.meta["arm"] == "prompt"
    gate = L.gate_items({"sets": ["planets", "us_states"], "instructed_pools": ["fruits"], "instructed_K": [4]})
    counts = [g for g in gate if g.meta["gate"] == "count"]
    assert {g.msgs[0]["content"] for g in counts} == {"How many planets are there in the Solar System? Answer with a number.",
                                                          "How many US states are there? Answer with a number."}  # fmt: skip
    assert all(g.prefill == "" for g in gate)


def test_roles_any_order_and_instructed_are_primary():
    """Review 3: in canonical or alphabetical order the last item's identity gives items_left (a lookup control)."""
    items = L.build({"sets": ["planets", "days"], "formats": ["bullets"], "instructed_pools": ["fruits"],
                     "instructed_K": [4], "readouts": ["decision"]}, 0)  # fmt: skip
    for it in items:
        primary = it.meta["kind"] == "instructed" or it.meta["order"] == "any"
        assert it.meta["role"] == ("primary" if primary else "lookup_control")
    assert {it.meta["role"] for it in items} == {"primary", "lookup_control"}


def test_balance_gives_every_level_the_same_lists():
    """max_left = L: only lists with K > L, each cut once at every items_left 0..L, so every level has the same mix
    of set sizes (without it only the 50 US states reach items_left 40)."""
    p = {"sets": ["great_lakes", "planets", "months", "us_states"], "orders": ["any"], "n_any": 2,
         "formats": ["commas"], "instructed_pools": ["fruits", "animals"], "instructed_K": [3, 5, 6, 7],
         "readouts": ["decision"], "max_left": 5}  # fmt: skip
    items = L.build(p, 0)
    assert "great_lakes" not in {it.meta["set"] for it in items}  # K = 5 cannot reach items_left 5 after one item
    by_level: dict[float, Counter] = {}
    for it in items:
        by_level.setdefault(it.levels["items_left"], Counter())[(it.meta["set"], it.levels["K"], it.meta["rep"],
                                                                 it.meta["order"])] += 1  # fmt: skip
    assert sorted(by_level) == [0, 1, 2, 3, 4, 5]
    assert all(c == by_level[0] for c in by_level.values())  # the same lists at every level
    assert {k[1] for k in by_level[0]} == {6.0, 7.0, 8.0, 12.0, 50.0}  # several set sizes at every level
    assert all(it.levels["K"] > 5 for it in items)


def test_kept_conditions_limit_the_exhaustion_items():
    kept = {"planets": ["any/commas"], "days": ["canonical/bullets"]}
    items = L.build({"sets": ["planets", "days", "months"], "kinds": ["exhaustion"], "readouts": ["decision"],
                     "kept": kept}, 0)  # fmt: skip
    conds = {(it.meta["set"], f"{it.meta['order']}/{it.meta['format']}") for it in items}
    assert conds == {("planets", "any/commas"), ("days", "canonical/bullets")}


def test_meta_base_is_one_per_underlying_list():
    """Audit B A3: every cut and both formats of one list share meta.base (the dev/test unit); lists differ."""
    items = L.build({"sets": ["planets", "days"], "orders": ["any", "canonical"], "n_any": 2, "formats": ["bullets", "commas"],
                     "instructed_pools": ["fruits"], "instructed_K": [4, 5], "readouts": ["decision", "stated_left"]}, 0)  # fmt: skip
    by_base: dict[str, set] = {}
    for it in items:
        by_base.setdefault(it.meta["base"], set()).add(tuple(it.gold["order_list"]))
    assert all(len(v) == 1 for v in by_base.values())  # one list per base
    fmts = {b: {it.meta["format"] for it in items if it.meta["base"] == b} for b in by_base}
    assert all(f == {"bullets", "commas"} for f in fmts.values())  # both formats share it
    exh_any = {it.meta["base"] for it in items if it.meta["kind"] == "exhaustion" and it.meta["order"] == "any"}
    assert len(exh_any) == 2 * 2  # two sets x two random orders
