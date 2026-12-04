"""Self-contained HTML pages read before any figure: fixed-seed raw examples, and one explorer per quantity.

Both open as Claude artifacts: a single file with its data inlined; the explorer loads Plotly from the jsDelivr CDN and
nothing else, the examples page loads nothing. Every string from the data is escaped (html.escape here; the explorer
builds its DOM with text nodes and attributes, never innerHTML). Each page carries its run id and a generated-at stamp.

Example rows (examples_page and the explorer's data["examples"]):
    id, level, split ("train" | "held-out" | ...), prompt (the rendered text), highlights [[start, end, label], ...]
    (character spans of the read positions in prompt), outputs {arm or name: text}, readouts {name: value}; any other
    key is shown as a field.

Explorer data (every panel optional; a missing one says so):
    meta          {quantity, model, layer, spec_sha, ...}: shown in the header
    examples      [row, ...]
    geometry      {layer: the pre-registered layer, layers: {"<l>": {levels: [...], train: [bool], centroids: [[pc1,
                  pc2(, pc3)], ...], kappa, null: [...], p}}}: centroids on the top PCs, kappa against its null
    frontier      {budgets: [nats], y: label, arms: {arm: {kl: [...], error: [...], lo: [...], hi: [...]}}}
    items         {y: label, arms: {arm: {target: [...], achieved: [...]}}}: per-item target vs achieved
    patching      {y: label, note, bars: [{name, value, lo, hi}]}: off-line sufficiency/necessity vs random subspaces
    discreteness  {t: [...], sensitivity: [...], bins: [...], occupancy: [...]}
    decision      {rule, result, verdict, links: {name: url}}
"""

from __future__ import annotations

import datetime as dt
import html
import json
import re
from pathlib import Path
from typing import Any

from curveline import io, plotting

RUN_DIR = re.compile(r"\d{8}-\d{6}_.+")
STANDARD = ("id", "level", "split", "prompt", "highlights", "outputs", "readouts")

CSS = """
:root { color-scheme: light dark; --bg: #ffffff; --plane: #f9f9f9; --ink: #191919; --ink2: #666666;
  --line: rgba(11,11,11,0.10); --mark: rgba(0,114,178,0.16); --accent: #0072B2; }
@media (prefers-color-scheme: dark) { :root { --bg: #191919; --plane: #0b0b0b; --ink: #efefef; --ink2: #9c9c9c;
  --line: rgba(255,255,255,0.10); --mark: rgba(58,159,216,0.30); --accent: #3A9FD8; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--plane); color: var(--ink); font: 15px/1.5 system-ui, -apple-system, "Segoe UI",
  sans-serif; }
main { max-width: 980px; margin: 0 auto; padding: 16px; }
h1 { font-size: 1.4em; margin: 0.2em 0; } h2 { font-size: 1.15em; margin: 1.6em 0 0.4em; }
h3 { font-size: 1em; margin: 0.8em 0 0.2em; }
.stamp, .muted { color: var(--ink2); font-size: 0.85em; }
section, article { background: var(--bg); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px;
  margin: 12px 0; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.3em 0; font: 13px/1.45 ui-monospace, Menlo, Consolas,
  monospace; }
pre.prompt { max-height: 26em; overflow: auto; background: var(--plane); padding: 8px; border-radius: 6px; }
mark { background: var(--mark); color: inherit; border-bottom: 2px solid var(--accent); }
mark::after { content: attr(data-label); font-size: 0.7em; vertical-align: super; color: var(--accent); }
.tag { display: inline-block; font-size: 0.8em; padding: 0 8px; border: 1px solid var(--line); border-radius: 10px;
  margin-left: 6px; }
table { border-collapse: collapse; font-size: 0.9em; } td, th { padding: 2px 10px 2px 0; text-align: left;
  vertical-align: top; }
.plot { width: 100%; height: 380px; } .row { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; }
.row > .plot { flex: 1 1 300px; }
"""


def _esc(x: Any) -> str:
    return html.escape(x if isinstance(x, str) else json.dumps(io.jsonable(x), ensure_ascii=False))


def _stamp() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def run_id_of(path: str | Path) -> str:
    """The run dir name (<stamp>_<id>) a page sits in, or "" outside a run dir."""
    return next((p.name for p in Path(path).resolve().parents if RUN_DIR.fullmatch(p.name)), "")


def highlighted(text: str, spans: list) -> str:
    """Escaped text with each [start, end, label] span wrapped in <mark data-label=label>; overlaps are clipped."""
    out, i = [], 0
    for start, end, label in sorted(spans, key=lambda s: s[0]):
        start = max(int(start), i)
        if start >= end:
            continue
        out += [_esc(text[i:start]), f'<mark data-label="{_esc(label)}">{_esc(text[start:end])}</mark>']
        i = int(end)
    return "".join(out) + _esc(text[i:])


def _fields(d: dict) -> str:
    rows = "".join(f"<tr><th>{_esc(k)}</th><td><pre>{_esc(v)}</pre></td></tr>" for k, v in d.items())
    return f"<table>{rows}</table>" if rows else ""


def _example(row: dict) -> str:
    tags = "".join(f'<span class="tag">{_esc(k)} {_esc(row[k])}</span>' for k in ("level", "split") if k in row)
    parts = [f"<header><b>{_esc(row.get('id', ''))}</b>{tags}</header>"]
    if "prompt" in row:
        parts.append(
            f'<h3>Prompt</h3><pre class="prompt">{highlighted(row["prompt"], row.get("highlights", []))}</pre>'
        )
    if row.get("outputs"):
        outs = "".join(f"<h3>{_esc(k)}</h3><pre>{_esc(v)}</pre>" for k, v in row["outputs"].items())
        parts.append(outs)
    if row.get("readouts"):
        parts.append("<h3>Readouts</h3>" + _fields(row["readouts"]))
    extra = {k: v for k, v in row.items() if k not in STANDARD}
    if extra:
        parts.append("<h3>Fields</h3>" + _fields(extra))
    return "<article>" + "".join(parts) + "</article>"


def _head(title: str, extra: str = "") -> str:
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{_esc(title)}</title><style>{CSS}</style>{extra}</head>\n"
    )


def examples_page(path: str | Path, title: str, rows: list[dict], *, intro: str, run_id: str | None = None) -> Path:
    """One HTML file listing fixed-seed examples: prompt with read positions highlighted, outputs, readouts, level."""
    run_id = run_id if run_id is not None else run_id_of(path)
    body = "".join(_example(r) for r in rows) or "<p>No examples.</p>"
    page = (
        _head(title)
        + f"<body><main><h1>{_esc(title)}</h1>"
        + f'<p class="stamp">run {_esc(run_id or "(none)")} · generated {_esc(_stamp())} · {len(rows)} examples</p>'
        + f"<p>{_esc(intro)}</p>{body}</main></body></html>\n"
    )
    return io.atomic_write_text(path, page)


def _inline_json(obj: Any) -> str:
    """JSON safe inside <script>: no '<', '>' or '&' survive as such."""
    return io.dumps(obj).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


EXPLORER_JS = r"""
const DATA = JSON.parse(document.getElementById("data").textContent);
const STYLE = JSON.parse(document.getElementById("style").textContent);
const $ = (id) => document.getElementById(id);
function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, String(v));
  for (const k of kids) e.append(k instanceof Node ? k : document.createTextNode(k == null ? "" : String(k)));
  return e;
}
const fmt = (v) => (v == null ? "n/a" : typeof v === "string" ? v : JSON.stringify(v));
const colour = (arm) => STYLE.arms[arm] || STYLE.grey;
function rgba(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}
function missing(id, what) { $(id).append(el("p", {class: "muted"}, `No ${what} in this run.`)); }
function plot(div, traces, layout) {
  const base = {
    font: {family: STYLE.font, color: STYLE.ink, size: 12}, paper_bgcolor: STYLE.surface, plot_bgcolor: STYLE.surface,
    margin: {l: 56, r: 16, t: 40, b: 72}, legend: {orientation: "h", x: 0, y: -0.25, yanchor: "top"},
    xaxis: {gridcolor: STYLE.grid, linecolor: STYLE.axis, zerolinecolor: STYLE.axis},
    yaxis: {gridcolor: STYLE.grid, linecolor: STYLE.axis, zerolinecolor: STYLE.axis}, hovermode: "closest",
  };
  const fig = clThemed({data: traces, layout: {...base, ...layout,
    xaxis: {...base.xaxis, ...(layout.xaxis || {})}, yaxis: {...base.yaxis, ...(layout.yaxis || {})}}});
  Plotly.react(div, fig.data, fig.layout, {responsive: true, displaylogo: false});
}

function highlighted(text, spans) {
  const pre = el("pre", {class: "prompt"});
  let i = 0;
  for (const [s0, e, label] of [...(spans || [])].sort((a, b) => a[0] - b[0])) {
    const s = Math.max(s0, i);
    if (s >= e) continue;
    pre.append(text.slice(i, s), el("mark", {"data-label": label}, text.slice(s, e)));
    i = e;
  }
  pre.append(text.slice(i));
  return pre;
}
function fields(obj) {
  const t = el("table");
  for (const [k, v] of Object.entries(obj)) t.append(el("tr", {}, el("th", {}, k), el("td", {}, el("pre", {}, fmt(v)))));
  return t;
}
function example(r) {
  const a = el("article", {}, el("header", {}, el("b", {}, r.id || "")));
  for (const k of ["level", "split"]) if (k in r) a.firstChild.append(el("span", {class: "tag"}, `${k} ${fmt(r[k])}`));
  if ("prompt" in r) a.append(el("h3", {}, "Prompt"), highlighted(r.prompt, r.highlights));
  for (const [k, v] of Object.entries(r.outputs || {})) a.append(el("h3", {}, k), el("pre", {}, fmt(v)));
  if (r.readouts) a.append(el("h3", {}, "Readouts"), fields(r.readouts));
  const extra = Object.fromEntries(Object.entries(r).filter(([k]) => !STYLE.standard.includes(k)));
  if (Object.keys(extra).length) a.append(el("h3", {}, "Fields"), fields(extra));
  return a;
}
function drawExamples() {
  const rows = DATA.examples || [];
  if (!rows.length) return missing("examples", "examples");
  const splits = [...new Set(rows.map((r) => r.split).filter((s) => s != null))];
  const pick = el("select", {"aria-label": "split"}, el("option", {value: ""}, "all splits"),
    ...splits.map((s) => el("option", {value: s}, s)));
  const list = el("div");
  const show = () => list.replaceChildren(...rows.filter((r) => !pick.value || r.split === pick.value).map(example));
  pick.addEventListener("change", show);
  $("examples").append(el("div", {class: "row"}, el("label", {}, "Show "), pick), list);
  show();
}

function drawGeometry() {
  const g = DATA.geometry;
  if (!g || !g.layers || !Object.keys(g.layers).length) return missing("geometry", "geometry");
  const keys = Object.keys(g.layers).sort((a, b) => a - b);
  const slider = el("input", {type: "range", min: 0, max: keys.length - 1, step: 1, "aria-label": "layer"});
  slider.value = Math.max(0, keys.indexOf(String(g.layer)));
  const label = el("b"), cent = el("div", {class: "plot"}), hist = el("div", {class: "plot"});
  const stats = el("p", {class: "muted"});
  $("geometry").append(el("div", {class: "row"}, el("span", {}, "Layer "), slider, label), stats,
    el("div", {class: "row"}, cent, hist));
  const draw = () => {
    const l = keys[slider.value], d = g.layers[l];
    label.textContent = `${l} ${String(l) === String(g.layer) ? "(pre-registered)" : "(exploratory)"}`;
    stats.textContent = `kappa ${fmt(d.kappa)} · null p ${fmt(d.p)} · ${(d.null || []).length} null draws`;
    const c = d.centroids || [], three = c.length && c[0].length >= 3, tr = d.train || c.map(() => true);
    const pts = (keep) => {
      const idx = c.map((_, i) => i).filter((i) => tr[i] === keep);
      const t = {mode: "markers+text", name: keep ? "training levels" : "held-out levels",
        x: idx.map((i) => c[i][0]), y: idx.map((i) => c[i][1]), text: idx.map((i) => fmt((d.levels || [])[i])),
        textposition: "top center", marker: {size: 9, color: STYLE.blue, symbol: keep ? "circle" : "circle-open",
        line: {width: 2, color: STYLE.blue}}, type: three ? "scatter3d" : "scatter"};
      if (three) t.z = idx.map((i) => c[i][2]);
      return t;
    };
    const path = {mode: "lines", name: "level order", x: c.map((p) => p[0]), y: c.map((p) => p[1]),
      line: {color: STYLE.grey, width: 2}, type: three ? "scatter3d" : "scatter"};
    if (three) path.z = c.map((p) => p[2]);
    plot(cent, [path, pts(true), pts(false)], {title: {text: "Centroids on the top PCs"},
      xaxis: {title: {text: "PC1"}}, yaxis: {title: {text: "PC2"}}});
    plot(hist, [{type: "histogram", x: d.null || [], name: "null", marker: {color: STYLE.grey}}],
      {title: {text: "Curvature index vs its null"}, xaxis: {title: {text: "kappa"}},
       yaxis: {title: {text: "null draws"}}, shapes: d.kappa == null ? [] : [{type: "line", x0: d.kappa,
       x1: d.kappa, yref: "paper", y0: 0, y1: 1, line: {color: STYLE.vermillion, width: 2}}]});
  };
  slider.addEventListener("input", draw);
  draw();
}

function drawFrontier() {
  const f = DATA.frontier;
  if (!f || !f.arms) return missing("frontier", "steering frontier");
  const traces = [];
  for (const [arm, d] of Object.entries(f.arms)) {
    if (d.lo && d.hi) {
      traces.push({x: d.kl, y: d.hi, mode: "lines", line: {width: 0}, showlegend: false, hoverinfo: "skip"});
      traces.push({x: d.kl, y: d.lo, mode: "lines", line: {width: 0}, fill: "tonexty",
        fillcolor: rgba(colour(arm), 0.15), showlegend: false, hoverinfo: "skip"});
    }
    traces.push({x: d.kl, y: d.error, mode: "lines+markers", name: arm,
      line: {color: colour(arm), width: 2, dash: STYLE.dash[arm] || "solid"}, marker: {color: colour(arm), size: 8}});
  }
  const shapes = (f.budgets || []).map((b) => ({type: "line", x0: b, x1: b, yref: "paper", y0: 0, y1: 1,
    line: {color: STYLE.grey, width: 1, dash: "dash"}}));
  const div = el("div", {class: "plot"});
  $("frontier").append(div);
  plot(div, traces, {title: {text: "Error to target against damage, per arm"},
    xaxis: {title: {text: "KL(steered || unsteered), nats"}}, yaxis: {title: {text: f.y || "error to target"}}, shapes});
}

function drawItems() {
  const it = DATA.items;
  if (!it || !it.arms) return missing("items", "per-item results");
  const arms = Object.keys(it.arms), traces = [];
  let lo = Infinity, hi = -Infinity;
  arms.forEach((arm, k) => {
    const d = it.arms[arm], off = (k - (arms.length - 1) / 2) * 0.08;
    for (const v of [...d.target, ...d.achieved]) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    traces.push({x: d.target.map((t) => t + off), y: d.achieved, mode: "markers", name: arm, opacity: 0.6,
      marker: {color: colour(arm), size: 8}});
  });
  traces.push({x: [lo, hi], y: [lo, hi], mode: "lines", name: "target = achieved",
    line: {color: STYLE.grey, dash: "dash", width: 1}});
  const div = el("div", {class: "plot"});
  $("items").append(div);
  plot(div, traces, {title: {text: "Per item: achieved against target level"}, xaxis: {title: {text: "target level"}},
    yaxis: {title: {text: it.y || "achieved level"}}});
}

function drawPatching() {
  const p = DATA.patching;
  if (!p || !p.bars) return missing("patching", "patching results");
  const b = p.bars, div = el("div", {class: "plot"});
  $("patching").append(div);
  if (p.note) $("patching").append(el("p", {class: "muted"}, p.note));
  plot(div, [{type: "bar", x: b.map((r) => r.name), y: b.map((r) => r.value),
    marker: {color: b.map((r) => (/random/i.test(r.name) ? STYLE.grey : STYLE.blue))},
    error_y: {type: "data", array: b.map((r) => (r.hi == null ? 0 : r.hi - r.value)),
      arrayminus: b.map((r) => (r.lo == null ? 0 : r.value - r.lo)), color: STYLE.ink2}}],
    {title: {text: "Off-line component vs random subspaces"}, yaxis: {title: {text: p.y || "effect"}}});
}

function drawDiscreteness() {
  const d = DATA.discreteness;
  if (!d) return missing("discreteness", "discreteness results");
  const a = el("div", {class: "plot"}), b = el("div", {class: "plot"});
  $("discreteness").append(el("div", {class: "row"}, a, b));
  plot(a, [{x: d.t, y: d.sensitivity, mode: "lines+markers", name: "sensitivity", line: {color: STYLE.blue, width: 2}}],
    {title: {text: "Local sensitivity along the path"}, xaxis: {title: {text: "path coordinate"}},
     yaxis: {title: {text: "sensitivity"}}});
  plot(b, [{type: "bar", x: d.bins, y: d.occupancy, name: "occupancy", marker: {color: STYLE.blue}}],
    {title: {text: "Occupancy"}, xaxis: {title: {text: "path coordinate"}}, yaxis: {title: {text: "items"}}});
}

function safeHref(url) {
  const u = String(url).trim();
  return /^[a-z][a-z0-9+.-]*:/i.test(u) && !/^https?:/i.test(u) ? null : u;
}
function drawDecision() {
  const d = DATA.decision;
  if (!d) return missing("decision", "decision");
  const t = el("table");
  for (const k of ["rule", "result", "verdict"]) if (k in d) t.append(el("tr", {}, el("th", {}, k), el("td", {}, fmt(d[k]))));
  $("decision").append(t);
  for (const [name, url] of Object.entries(d.links || {})) {
    const href = safeHref(url);
    $("decision").append(el("p", {}, href ? el("a", {href}, name) : `${name}: ${url}`));
  }
}

const meta = DATA.meta || {};
$("meta").textContent = Object.entries(meta).map(([k, v]) => `${k} ${fmt(v)}`).join(" · ");
for (const draw of [drawExamples, drawGeometry, drawFrontier, drawItems, drawPatching, drawDiscreteness, drawDecision]) {
  try { draw(); } catch (e) { console.error(e); }
}
"""

PANELS = (
    ("examples", "Raw examples"),
    ("geometry", "Geometry by layer"),
    ("frontier", "Steering frontier"),
    ("items", "Per-item calibration"),
    ("patching", "Patching"),
    ("discreteness", "Discreteness"),
    ("decision", "Decision card"),
)


def explorer(path: str | Path, title: str, data: dict, *, run_id: str | None = None) -> Path:
    """One HTML file per quantity: data inlined as JSON, Plotly from the CDN, the panels in PANELS order."""
    run_id = run_id if run_id is not None else data.get("meta", {}).get("run_id") or run_id_of(path)
    style = {
        "arms": plotting.ARMS,
        "dash": plotting.DASH,
        "grey": plotting.GREY,
        "blue": plotting.BLUE,
        "vermillion": plotting.VERMILLION,
        "ink": plotting.INK,
        "ink2": plotting.INK_2,
        "grid": plotting.GRID,
        "axis": plotting.AXIS,
        "surface": plotting.SURFACE,
        "font": plotting.FONT,
        "standard": list(STANDARD),
    }
    sections = "".join(f'<section><h2>{_esc(name)}</h2><div id="{key}"></div></section>' for key, name in PANELS)
    page = (
        _head(title, f'<script src="{plotting.PLOTLY_CDN}"></script>')
        + f"<body><main><h1>{_esc(title)}</h1>"
        + f'<p class="stamp">run {_esc(run_id or "(none)")} · generated {_esc(_stamp())}</p>'
        + f'<p class="muted" id="meta"></p>{sections}</main>\n'
        + f'<script id="data" type="application/json">{_inline_json(data)}</script>\n'
        + f'<script id="style" type="application/json">{_inline_json(style)}</script>\n'
        + f"<script>\n{plotting.THEME_JS}{EXPLORER_JS}</script></body></html>\n"
    )
    return io.atomic_write_text(path, page)
