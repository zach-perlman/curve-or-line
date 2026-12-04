from __future__ import annotations

import re

from curveline.tasks import neutral as NT


def test_neutral_prompts():
    items = NT.build()
    texts = [i.msgs[0]["content"] for i in items]
    assert len(items) == 100 and len(set(texts)) == 100 and len({i.id for i in items}) == 100
    banned = re.compile(
        r"budget|tool call|how many|\blist\b|confiden|\bsure\b|refus|\bcount(s|ing|ed)?\b|remaining|\bleft\b", re.I
    )
    assert not [t for t in texts if banned.search(t)]
    assert {i.task for i in items} == {"neutral"} and all(i.template.startswith("neutral:") for i in items)
    assert items == NT.build()
