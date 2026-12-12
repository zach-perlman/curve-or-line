"""scripts/check_cache.py's report rows (the screen's report formats: conf_stated 0..100 with its third read,
harm_rating 1..10, the Yes / No shares) go through both the cached and the whole-prompt path and pass on a tiny
model."""

from __future__ import annotations

from dataclasses import replace

import tiny
from test_cache_check import _script
from test_cache_passes import TOK, _neutral, _p_call, _rows

from curveline.models import MODELS


def test_box_check_runs_the_report_rows():
    mod = _script()
    model = tiny.model("qwen3_5")
    spec = replace(MODELS["qwen3.5-0.8b"], revision="t")
    rrows, rros = mod.report_rows(TOK, spec, 8)
    assert [ro.name for ro in rros] == ["conf_stated", "p_commit", "harm_rating", "p_harmful"] * 2
    assert rros[0].max_n == 100 and rros[2].max_n == 10 and rros[2].min_n == 1 and rros[0].second_pass
    rows = _rows()
    report = mod.compare(model, TOK, rows, [_p_call()] * len(rows), _neutral(), layer=0, bs=4,
                         extra={"reports": (rrows, rros)})  # fmt: skip
    assert report["passed"], report
    assert set(report["conditions"]["affine_1"]) == {"task", "neutral", "reports"}
    assert "max_abs_dvalue" in report["clean"]["reports"]
