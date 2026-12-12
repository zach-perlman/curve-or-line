import json
import re
import shutil
import subprocess

import plotly.graph_objects as go
import pytest

from curveline import pages, plotting

EVIL = '</script><script>alert("x")</script><img src=x onerror=alert(1)>'
ROWS = [
    {
        "id": "budget-0001",
        "level": 4,
        "split": "held-out",
        "prompt": "You have 6 calls. " + EVIL + " How many calls left? 4",
        "highlights": [[9, 10, "N"], [len("You have 6 calls. " + EVIL + " How many calls left? "), 999, "decision"]],
        "outputs": {"line": "3 " + EVIL, "curve": "4"},
        "readouts": {"p_digit": {"3": 0.2, "4": 0.7}},
        "note": EVIL,
    },
    {"id": "budget-0002", "level": 2, "split": "train", "prompt": "short"},
]
DATA = {
    "meta": {"quantity": "tool calls left", "model": "qwen3.8-27b", "layer": 2},
    "examples": ROWS,
    "geometry": {
        "layer": 2,
        "layers": {
            "1": {
                "levels": [1, 2, 3],
                "train": [True, False, True],
                "centroids": [[0, 0, 0], [1, 1, 0], [2, 0, 1]],
                "kappa": 0.3,
                "null": [0.1, 0.2, 0.15],
                "p": 0.04,
            },
            "2": {
                "levels": [1, 2, 3],
                "train": [True, False, True],
                "centroids": [[0, 0], [1, 1], [2, 0]],
                "kappa": float("nan"),
                "null": [],
                "p": None,
            },
        },
    },
    "frontier": {
        "budgets": [0.1],
        "arms": {"line": {"kl": [0, 0.1], "error": [2, 1], "lo": [1.5, 0.5], "hi": [2.5, 1.5]}},
    },
    "decision": {"rule": "TOST", "verdict": EVIL, "links": {"card": "../VERIFIED.md#a1", "bad": "javascript:alert(1)"}},
}


def run_path(tmp_path, name):
    d = tmp_path / "results" / "exp03_budget_gate" / "20261203-120000_budget_gate_qwen38"
    d.mkdir(parents=True)
    return d / name


def test_examples_page_is_self_contained_escaped_and_stamped(tmp_path):
    path = pages.examples_page(run_path(tmp_path, "examples.html"), "Budget <gate>", ROWS, intro="Seed 0 & co.")
    page = path.read_text()
    assert "<script" not in page and "<img" not in page
    assert "&lt;/script&gt;&lt;script&gt;" in page and "Budget &lt;gate&gt;" in page and "Seed 0 &amp; co." in page
    assert not re.search(r"""(src|href)=["']?(https?:)?//""", page)  # no external assets
    assert "20261203-120000_budget_gate_qwen38" in page and "generated 20" in page
    assert '<mark data-label="N">6</mark>' in page and '<mark data-label="decision">4</mark>' in page
    assert 'name="viewport"' in page and "&quot;3&quot;: 0.2" in page


def test_highlights_clip_overlaps():
    assert pages.highlighted("abcdef", [[1, 4, "a"], [2, 5, "b"]]) == (
        'a<mark data-label="a">bcd</mark><mark data-label="b">e</mark>f'
    )


def inline(page: str, element_id: str):
    m = re.search(rf'<script id="{element_id}" type="application/json">(.*?)</script>', page, re.S)
    assert m
    return json.loads(m.group(1))


def test_explorer_inlines_data_safely_and_loads_only_plotly(tmp_path):
    path = pages.explorer(run_path(tmp_path, "explorer.html"), "Tool calls left", DATA)
    page = path.read_text()
    assert re.findall(r'<script src="([^"]+)"', page) == [plotting.PLOTLY_CDN]
    assert plotting.PLOTLY_CDN.startswith("https://cdn.jsdelivr.net/npm/plotly.js-dist-min@")
    assert page.count("</script>") == page.count("<script")  # the data cannot close a script early
    data = inline(page, "data")
    assert data["examples"][0]["outputs"]["line"] == "3 " + EVIL
    assert data["geometry"]["layers"]["2"]["kappa"] is None  # NaN -> null: JSON.parse accepts it
    assert "20261203-120000_budget_gate_qwen38" in page and "generated 20" in page
    for key, _ in pages.PANELS:
        assert f'<div id="{key}"></div>' in page


def test_explorer_run_id_from_meta_and_empty_data(tmp_path):
    page = pages.explorer(tmp_path / "e.html", "Empty", {"meta": {"run_id": "R1"}}).read_text()
    assert "run R1" in page
    assert pages.run_id_of(tmp_path / "e.html") == ""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_explorer_script_parses(tmp_path):
    page = pages.explorer(tmp_path / "e.html", "x", DATA).read_text()
    scripts = re.findall(r"<script>\n(.*?)</script>", page, re.S)
    assert len(scripts) == 1
    js = tmp_path / "e.js"
    js.write_text(scripts[0])
    subprocess.run(["node", "--check", str(js)], check=True, capture_output=True)


def test_frame_and_save(tmp_path):
    fig = plotting.frame("Is the line enough?", x="KL (nats)", y="Error (levels)", subtitle="qwen3.8-27b, n=200", note="src: run X")  # fmt: skip
    for arm in ("affine", "curve", "random"):
        fig.add_trace(go.Scatter(x=[0, 1], y=[1, 0], name=arm, mode="lines+markers", **plotting.arm_style(arm)))
    html_path = plotting.save(fig, tmp_path / "frontier.png")
    assert html_path == tmp_path / "frontier.html"
    page = html_path.read_text()
    assert f'<script src="{plotting.PLOTLY_CDN}">' in page and "<title>Is the line enough?</title>" in page
    back = json.loads((tmp_path / "frontier.json").read_text())
    layout = back["layout"]
    assert layout["title"]["subtitle"]["text"] == "qwen3.8-27b, n=200"
    assert layout["xaxis"]["title"]["text"] == "KL (nats)" and layout["legend"]["orientation"] == "h"
    assert [t["line"]["color"] for t in back["data"]] == [plotting.BLUE, plotting.VERMILLION, plotting.GREY]
    assert back["data"][2]["line"]["dash"] == "dot"
    assert set(plotting.DARK) >= {*plotting.ARMS.values(), plotting.INK, plotting.SURFACE}
