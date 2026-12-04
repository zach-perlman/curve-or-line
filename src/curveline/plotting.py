"""Figures: one Plotly frame, one palette, one save. Every figure goes through here.

Conventions (from the last project's figures)
- The title asks the question; the subtitle says what was run (model, n, layer); a muted note under the plot says
  where the numbers come from. Axis labels carry units. Legend below the plot.
- Colour is role: one colour per arm (ARMS), grey only for controls (unsteered, random), hollow markers for post hoc.
  Okabe-Ito hues, checked with the dataviz validator: light steps on white, darker steps on the dark surface
  (DARK maps each light colour to its dark step; the saved page switches with the viewer's colour scheme).
- save() writes <name>.html (Plotly from the jsDelivr CDN, pinned to the version this plotly writes for) and
  <name>.json (the figure, for re-styling without re-running).
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs_version

from curveline import io

PLOTLY_CDN = f"https://cdn.jsdelivr.net/npm/plotly.js-dist-min@{get_plotlyjs_version()}/plotly.min.js"

# Okabe-Ito. Light steps pass the validator on #ffffff (orange and sky sit under 3:1: legends and labels always on).
BLUE, ORANGE, GREEN, VERMILLION, PURPLE, SKY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"
GREY = "#8C8C8C"  # controls only
PALETTE = [BLUE, ORANGE, GREEN, VERMILLION, PURPLE, SKY]
INK, INK_2, GRID, AXIS, SURFACE = "#191919", "#666666", "#E7E7E7", "#C2C2C2", "#FFFFFF"
# Light -> dark step of every colour a figure may carry (series and chrome).
DARK = {
    BLUE: "#1F80C0",
    ORANGE: "#D08C00",
    GREEN: "#009E73",
    VERMILLION: "#D55E00",
    PURPLE: "#CC79A7",
    SKY: "#3A9FD8",
    GREY: "#8C8C8C",
    INK: "#EFEFEF",
    INK_2: "#9C9C9C",
    GRID: "#303030",
    AXIS: "#474747",
    SURFACE: "#191919",
}
ARMS = {
    "unsteered": GREY,
    "random": GREY,
    "curve_shuffled": GREY,
    "prompting": ORANGE,
    "affine": BLUE,  # the headline line
    "line_point": SKY,
    "curve": VERMILLION,  # the headline curve (projection form)
    "curve_point": VERMILLION,
    "chord": GREEN,
    "snap": GREEN,
    "snap_lo": GREEN,
    "snap_hi": GREEN,
    "oracle": INK,
    "additive": GREEN,
}
DASH = {"random": "dot", "curve_shuffled": "dash", "curve_point": "dash", "line_point": "dash", "snap": "dot",
        "snap_lo": "dot", "snap_hi": "dot", "additive": "dashdot"}  # fmt: skip
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

# JS: swap a figure's light colours for their dark steps when the viewer prefers dark (used by pages.py too).
THEME_JS = (
    "const CL_DARK = " + json.dumps({k.upper(): v for k, v in DARK.items()}) + ";\n"
    "function clThemed(fig) {\n"
    "  if (!window.matchMedia('(prefers-color-scheme: dark)').matches) return fig;\n"
    "  const re = new RegExp(Object.keys(CL_DARK).join('|'), 'gi');  // one pass: no colour is swapped twice\n"
    "  return JSON.parse(JSON.stringify(fig).replace(re, (m) => CL_DARK[m.toUpperCase()]));\n"
    "}\n"
)


def frame(title: str, *, x: str, y: str, subtitle: str = "", note: str = "") -> go.Figure:
    """An empty figure in the house style: question title, run subtitle, unit-carrying axis labels, legend below,
    muted note under the plot."""
    fig = go.Figure()
    axis = {"gridcolor": GRID, "linecolor": AXIS, "zerolinecolor": AXIS, "tickfont": {"color": INK_2}}
    fig.update_layout(
        title={"text": title, "subtitle": {"text": subtitle, "font": {"color": INK_2}}, "xref": "paper", "x": 0},
        xaxis={**axis, "title": {"text": x, "font": {"color": INK_2}}},
        yaxis={**axis, "title": {"text": y, "font": {"color": INK_2}}},
        font={"family": FONT, "color": INK, "size": 13},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        legend={"orientation": "h", "x": 0, "y": 0, "yref": "container", "yanchor": "bottom", "font": {"color": INK_2}},
        margin={"l": 64, "r": 24, "t": 84, "b": 136},
        hovermode="closest",
    )
    if note:
        fig.add_annotation(
            text=note, xref="paper", yref="paper", x=0, y=0, yshift=-64, showarrow=False, xanchor="left", yanchor="top",
            font={"size": 11, "color": INK_2},
        )  # fmt: skip
    return fig


def arm_style(arm: str) -> dict[str, Any]:
    """Line and marker style of an arm (colour by role, dotted grey for the random control)."""
    colour = ARMS.get(arm, GREY)
    return {
        "line": {"color": colour, "width": 2, "dash": DASH.get(arm, "solid")},
        "marker": {"color": colour, "size": 8},
    }


def page(title: str, fig_json: str) -> str:
    """A standalone HTML page drawing one figure (given as Plotly JSON), themed for light or dark viewers."""
    safe = fig_json.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>:root {{ color-scheme: light dark; }} body {{ margin: 0; background: {SURFACE}; }}
@media (prefers-color-scheme: dark) {{ body {{ background: {DARK[SURFACE]}; }} }}
#fig {{ width: 100%; height: 100vh; min-height: 420px; }}</style>
<script src="{PLOTLY_CDN}"></script></head>
<body><div id="fig"></div>
<script id="fig-data" type="application/json">{safe}</script>
<script>
{THEME_JS}const fig = clThemed(JSON.parse(document.getElementById("fig-data").textContent));
Plotly.newPlot("fig", fig.data, fig.layout, {{responsive: true, displaylogo: false}});
</script></body></html>
"""


def save(fig: go.Figure, path: str | Path) -> Path:
    """Write <path>.html and <path>.json (the suffix of `path`, if any, is replaced). Returns the .html path."""
    path = Path(path)
    fig_json = fig.to_json()
    assert fig_json is not None
    io.atomic_write_text(path.with_suffix(".json"), fig_json)
    title = fig.layout.title.text or path.stem  # pyright: ignore[reportAttributeAccessIssue]
    return io.atomic_write_text(path.with_suffix(".html"), page(str(title), fig_json))
