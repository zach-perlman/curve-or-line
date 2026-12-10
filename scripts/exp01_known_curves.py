"""exp01: rung 0 / Gate A. Can the test see a curve that matters, and does it call a planted line straight?

Per task in params.tasks (months: month arithmetic read at the answer token, a Wurgaft-style control (answer
centroids at the final token, not Engels' input-month token), a circle; linepos: characters left in hard-wrapped prose,
the Simplex / Gurnee character-count curve, a code check), with the same library functions exp10-13 use:
  harvest the layers -> dev CV R^2 per layer -> candidates (params.min_layer: none below it) -> layer rule on dev
  items (the better of affine / curve efficacy at the pick budget: the dev anchor, else 0.2 nats; review 6; 0.05 nats
  reported as a secondary) with the margins, in-between test and curve dimension
  frozen there -> arms at held-out levels (params.arms; for linepos affine, curve and oracle only) -> the patch test
  (the off-line swap on top of the affine edit against norm-matched random steps) -> planted codes in the same real
  activations (rows permuted): an even and a log line (negative controls) and a mild arc (kappa params.arc_kappa: the
  sensitivity control) -> geometry.analyse of the real code and the plants. The geometry analyses (sweep, full nulls,
  plants) run in params.workers worker processes while the GPU steers (pipeline.Pool), so the GPU never waits on them.
Gate A, per gating task (params.tasks.<t>.gating, default true): the known curve is "curved" and not a line plus an
end-level hinge, its patch is beyond random (lower 95% bounds above params.patch_floor, default half the pooled
margin), every planted line is neither curved nor beyond random, and the planted arc is called curved. Gate A passes
iff every gating task passes (gating set: months on Qwen3.6, review 3; linepos is a code check). tasks.<t>.
positive_control: affine vs curve (pooled, with its margins and gates) at the task's primary budget; exp13 re-reads
it at each rung's own primary budget (pipeline.controls_at) and lets "line enough" stand only if months reads "curve
better" there and its planted arc is curved.

params.tasks.<t>.simplex (Gemma-2-9B linepos, B1): a second harvest with Simplex's design (level c, params given in
the spec, e.g. c 10..150, lines >= 3) at params.simplex.layers: per layer the c-binned centroid spectrum
(geometry.spectrum: raw / corrected kappa, top-3 share, PCs above noise, n95) and the (w, c) cell variance shares by c
and by r (geometry.grouping_shares), beside Simplex's published values; and their count injection (w* = 90:
additive U U^T (mu(c*, w*) - mu(c, w)) with U the top-8 sheet PCs, at layers params.simplex.inject_layers on the read
token and the two before it, reads at width 90 with a 5-letter next word; peak P(newline) over c*, clean, and a
norm-matched random step), beside 0.972 at c* = 84 vs 0.008 / 0.008.

Writes self_test.json, per task <task>/ (items.jsonl, rows.jsonl, geometry.json, frontier.npz, table.json,
margin.json, patching.json, planted.json, discreteness.json, kappa_by_layer.html, frontier.html, explorer.html,
simplex.json), summary.json (gate_A) and gate_note.md. Discreteness (dev rows, the model's own dtype) runs last; its
failure is recorded, never fatal.
"""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from curveline import analysis, geometry, io, models, pages, passes, pipeline, plotting, prompts, report, steer
from curveline.run import JobSpec, get_logger
from curveline.tasks.base import write_items
from curveline.tasks.linepos import strip_gutenberg

DEFAULTS: dict[str, Any] = {
    "tasks": {},
    "books": [],
    "cache_dir": "data/raw",
    "planted": ["even", "log", "arc"],
    "arc_kappa": 0.15,  # the planted arc's noise-free kappa: a mild bend
    "gating": True,
    "min_layer": None,  # candidate layers at or above it only (Gemma-2-9B linepos: r is formed from layer 15 on)
    "simplex": None,  # {level_key, level_range, row_where, per_level, layers, inject_layers, w_star, next_len, ...}
    # review 6: the known curves keep their pre-review-6 steering (no collateral KL, no misaimed arm): their frontier
    # is the descriptive positive control, read on params.kl_axis with the per-row metric. Review 7: no affine_norm
    # arm either; their fits follow the review-7 rules (level-slope direction, cross-fitted knots), as the rungs' do
    "collateral": None,
    "misaimed": False,
    "affine_norm": False,
}
# Simplex (Michaud et al., 2 Dec 2026), Gemma-2-9B prose, c 10-150 (review 3, method_papers.md: computed from their
# committed JSON): corrected kappa, raw kappa, (w, c) cell variance share grouped by r and by c, and the injection.
SIMPLEX = {
    "kappa": {10: 0.331, 11: 0.471, 12: 0.366, 13: 0.404, 14: 0.440, 15: 0.185, 20: 0.075, 30: 0.042},
    "kappa_raw": {10: 0.356, 11: 0.482, 12: 0.382, 13: 0.419, 14: 0.454, 15: 0.239, 20: 0.154, 30: 0.139},
    "pcs_above_noise": {10: 5, 11: 7, 12: 7, 13: 7, 14: 7, 15: 5, 20: 3, 30: 2},
    "by_r": {11: 0.08, 12: 0.24, 14: 0.25, 15: 0.62, 20: 0.74, 30: 0.84},
    "by_c": {8: 0.86, 9: 0.86, 10: 0.86, 11: 0.86, 12: 0.70, 15: 0.33, 30: 0.16},
    "injection": {"peak": 0.972, "argmax_c": 84, "clean": 0.008, "random": 0.008, "w_star": 90, "layers": [10, 14]},
}


def fetch_books(urls: list[str], cache_dir: str | Path) -> list[Path]:
    """Local copies of public-domain books with Gutenberg's header and licence stripped (a local path is used as is)."""
    out = []
    for u in urls:
        if Path(u).exists():
            out.append(Path(u))
            continue
        path = Path(cache_dir) / f"gutenberg_{'_'.join(re.findall(r'\d+', u)) or 'book'}.txt"
        if not path.exists():
            with urllib.request.urlopen(u, timeout=60) as r:  # fixed public https URLs from the job spec
                text = r.read().decode("utf-8", errors="replace")
            path.parent.mkdir(parents=True, exist_ok=True)
            io.atomic_write_text(path, strip_gutenberg(text) + "\n")
        out.append(path)
    return out


def gate_a(geo: dict[str, Any], beyond_random: bool, planted: dict[str, dict[str, Any]]) -> dict[str, bool]:
    """Gate A for one task: "curved" and not a line plus an end-level hinge, the patch beyond random, every planted
    line passing (not curved, no patch effect) and the planted arc detected (curved)."""
    lines = [v for k, v in planted.items() if k != "arc"]
    gate = {
        "curved": geo["verdict"] == "curved",
        "no_line_plus_hinge": not geo["line_plus_hinge"],
        "patch_beyond_random": beyond_random,
        "planted_lines_pass": all(v["passes"] for v in lines),
        "planted_arc_detected": planted["arc"]["passes"] if "arc" in planted else True,
    }
    return {**gate, "passed": all(gate.values())}


def plant_patch(ctx: pipeline.Ctx, h: pipeline.Harvest, layer: int, out: dict, X: np.ndarray, floor: float) -> dict:
    """The patch test on a planted line's fit (the same rows as the real patch test): a planted code the model never
    reads must not pass it."""
    p, lv = ctx.p, h.levels
    s, train = h.split, h.split["train"]
    steer.leakage_check(
        h.ids[train], h.ids[s["heldout"] | s["extrap"]], fit_levels=lv[train], train_levels=s["train_levels"]
    )
    fit = analysis.fit_arms(X[train], lv[train], h.off(layer), k_pca=len(out["fit"].pca), seed=ctx.seed)
    idx, by, u = out["patch_idx"], out["res"].get("by"), out["units"]
    return passes.patching(
        ctx.model,
        ctx.tok,
        layer=layer,
        fit=fit,
        rows=[out["rows"][i] for i in idx],
        ros=[out["ros"][i] for i in idx],
        targets=out["heldout_levels"],
        target_acts={t: X[lv == t].mean(0) for t in out["heldout_levels"]},
        table=out["table"],
        by=None if by is None else by[idx],
        period=p["period"],
        floor=floor,
        n_random=p["n_random"],
        seed=ctx.seed,
        n_boot=p["n_boot"],
        bs=p["bs"],
        clusters=u["cluster"][idx],
        strata=u["stratum"][idx] if "stratum" in u else None,
    )


def simplex_check(ctx: pipeline.Ctx, items: list, cfg: dict[str, Any], pool: pipeline.Pool) -> dict[str, Any]:
    """B1: Simplex's c-binned spectrum, (w, c) variance shares and count injection on a harvest with their design."""
    p = {**ctx.p, "level_key": cfg.get("level_key", "c"), "level_range": cfg.get("level_range", [10, 150]),
         "row_where": cfg.get("row_where", {"line": [3, None]}), "per_level": cfg.get("per_level", 200),
         "layers": cfg.get("layers", list(range(8, 31))), "readouts": ["p_newline"], "max_reads": None}  # fmt: skip
    sctx = pipeline.Ctx(ctx.model, ctx.tok, ctx.spec, ctx.items, p, ctx.seed)
    h = pipeline.build_harvest(sctx, items)
    cl = prompts.cluster_ids(ctx.items, h.rows, "item")
    w, c = h.cov("w"), h.levels
    ok = np.isin(c, [x for x in np.unique(c) if len(set(cl[c == x].tolist())) >= 4])  # split halves need items
    spec_f = {ly: pool.submit(geometry.spectrum, h.acts[ly][ok], c[ok], cl[ok], seed=ctx.seed) for ly in h.layers}
    shares = {ly: geometry.grouping_shares(h.acts[ly], w, c, seed=ctx.seed) for ly in h.layers}
    inj = count_injection(sctx, h, cfg)
    return {
        "n_rows": len(h.rows),
        "levels_kept": len(np.unique(c[ok])),
        "layers": {
            str(ly): {
                **spec_f[ly].result(),
                **shares[ly],
                "simplex": {k: SIMPLEX[k].get(ly) for k in ("kappa", "kappa_raw", "pcs_above_noise", "by_r", "by_c")},
            }
            for ly in h.layers
        },
        "injection": inj,
    }


def count_injection(ctx: pipeline.Ctx, h: pipeline.Harvest, cfg: dict[str, Any]) -> dict[str, Any]:
    """Simplex's width-conditioned count injection: rows at width w* whose next word has next_len letters; per layer L
    in inject_layers, U_L = the top-`rank` right singular vectors of the centred (c, w) cell means (the sheet), and each
    row gets h + U_L U_L^T (mu_L(c*, w*) - mu_L(c, w)) on its read token and the `back` tokens before it, for every c*
    with a cell at w* from c_min (default w* - 30) in steps of c_step cells; mean P(newline) per c*, clean, and a
    norm-matched random step at the peak c*."""
    w_star, nl = float(cfg.get("w_star", 90)), cfg.get("next_len", 5)
    lo, hi = cfg.get("inject_layers", [10, 14])
    layers = [ly for ly in range(lo, hi + 1) if ly in h.acts]
    w, c = h.cov("w"), h.levels
    rows_i = [
        i for i, r in enumerate(h.rows) if r.cov.get("w") == w_star and (nl is None or r.cov.get("next_len") == nl)
    ]
    if not rows_i or not layers:
        return {"skipped": f"{len(rows_i)} reads at w* {w_star:g} with next_len {nl}; layers {layers}"}
    rank, back = int(cfg.get("rank", 8)), int(cfg.get("back", 2))
    cells = sorted({(float(a), float(b)) for a, b in zip(w, c, strict=True)})
    mu = {ly: {k: h.acts[ly][(w == k[0]) & (c == k[1])].mean(0) for k in cells} for ly in layers}
    U = {}
    for ly in layers:
        M = np.stack(list(mu[ly].values()))
        U[ly] = np.linalg.svd(M - M.mean(0), full_matrices=False)[2][:rank]
    rows = [h.rows[i] for i in rows_i]
    ros = prompts.readouts_of(ctx.tok, ctx.spec, ctx.items, rows, "p_newline")
    clean = float(np.nanmean(passes.measure(ctx.model, ctx.tok, rows, ros=ros, bs=ctx.p["bs"])["value"]))

    def deltas(cs: float) -> list[dict[int, np.ndarray]]:
        return [{ly: U[ly].T @ (U[ly] @ (mu[ly][(w_star, cs)] - mu[ly][(float(w[i]), float(c[i]))])) for ly in layers}
                for i in rows_i]  # fmt: skip

    def run(ds: list[dict[int, np.ndarray]]) -> float:
        scopes = [passes.Scope(tuple((ly, steer.add_fn(d[ly], 1.0)) for ly in layers), back=back) for d in ds]
        return float(np.nanmean(passes.measure(ctx.model, ctx.tok, rows, ros=ros, fn_of=lambda i: scopes[i],
                                               bs=ctx.p["bs"])["value"]))  # fmt: skip

    c_min = float(cfg.get("c_min", w_star - 30))
    stars = [k[1] for k in cells if k[0] == w_star and k[1] >= c_min][:: int(cfg.get("c_step", 2))]
    by_c = {f"{cs:g}": run(deltas(cs)) for cs in stars}
    peak_c = max(by_c, key=lambda k: by_c[k])
    rng = np.random.default_rng(ctx.seed)

    def matched(x: np.ndarray) -> np.ndarray:
        v = rng.standard_normal(len(x))
        return v / np.linalg.norm(v) * np.linalg.norm(x)

    rand = [{ly: matched(x) for ly, x in d.items()} for d in deltas(float(peak_c))]
    return {"n_rows": len(rows), "layers": layers, "rank": rank, "back": back, "clean": clean, "by_c": by_c,
            "peak": by_c[peak_c], "argmax_c": float(peak_c), "random_at_peak": run(rand),
            "simplex": SIMPLEX["injection"]}  # fmt: skip


def run_task(name: str, ctx: pipeline.Ctx, items: list, tdir: Path, spec: JobSpec, pool: pipeline.Pool) -> dict:
    """Everything exp10-13 do for one task, in memory, plus the planted codes; returns the task's summary."""
    p, log = ctx.p, get_logger(spec.exp)
    write_items(tdir / "items.jsonl", items)
    h = pipeline.build_harvest(ctx, items)
    prompts.save_rows(tdir / "rows.jsonl", h.rows)
    log.info(f"{name}: {len(h.rows)} rows x {len(h.layers)} layers")
    cl = prompts.cluster_ids(ctx.items, h.rows, p["cluster_by"])
    sweep_f = pipeline.submit_geometry(pool, h, h.layers, p, ctx.seed, clusters=cl, n_null=p["n_null_sweep"],
                                       n_boot=p["n_boot_sweep"])  # fmt: skip
    r2 = pipeline.r2_by_layer(h, h.layers, cl, ctx.seed)
    allowed = {k: v for k, v in r2.items() if p["min_layer"] is None or k >= p["min_layer"]}
    cands = analysis.candidates(allowed, p["n_candidates"])
    chosen = pipeline.pick(ctx, h, r2, layers=cands, margin_factor=spec.sesoi.get("half_gap", 0.5))
    layer = chosen["rule"]["layer"]
    kw = {"clusters": cl, "n_null": p["n_null"], "n_boot": p["n_boot_geometry"]}
    full_f = pipeline.submit_geometry(pool, h, [layer], p, ctx.seed, **kw)
    plants = {sp: analysis.planted_line(h.acts[layer], h.levels, spacing=sp, seed=ctx.seed, kappa=p["arc_kappa"],
                                        clusters=cl) for sp in p["planted"]}  # fmt: skip
    plant_f = {sp: pipeline.submit_geometry(pool, h, [layer], p, ctx.seed, acts={layer: X}, **kw)[layer]
               for sp, X in plants.items()}  # fmt: skip
    mg = chosen["margin"]
    sesoi = mg["value"]
    floor = pipeline.patch_floor(p, sesoi)
    out = pipeline.confirm(ctx, h, layer, name, floor=floor, budgets=spec.kl_budgets)
    plant_pat = {sp: plant_patch(ctx, h, layer, out, X, floor) for sp, X in plants.items() if sp != "arc"}
    budgets = analysis.budgets_of(spec.kl_budgets, out["anchor_kl"])
    held = analysis.subset(out["res"], out["heldout_levels"])
    ana = analysis.analyse_arms(
        held,
        budgets=budgets,
        sesoi=sesoi,
        margins=mg["per_level"],
        in_between={k: v.get("ok") for k, v in mg["in_between"].items()},
        table=out["table"],
        period=p["period"],
        axis=p["kl_axis"],
        n_boot=p["n_boot"],
        seed=ctx.seed,
    )
    bname = analysis.primary(budgets, p["primary_budget"])
    primary_cmp = ana["by_budget"][bname]["comparisons"].get("affine_vs_curve", {})
    positive = {
        "comparison": "affine_vs_curve",
        "budget": bname,
        "margin": sesoi,
        "verdict": primary_cmp.get("verdict"),
    }
    geo = {k: f.result() for k, f in sweep_f.items()}
    full = {layer: full_f[layer].result()}
    plant = {}
    for sp, f in plant_f.items():
        g = f.result()
        pat = plant_pat.get(sp)
        ok = (
            g["verdict"] == "curved"
            if sp == "arc"
            else g["verdict"] != "curved" and pat is not None and not pat["beyond_random"]
        )
        plant[sp] = {"verdict": g["verdict"], "kappa": g["kappa"], "kappa_ci": g["kappa_ci"], "p": g["p"],
                     "n_rows": g["n_rows"], "patching": pat, "passes": ok}  # fmt: skip
    gate = gate_a(full[layer], out["patching"].get("beyond_random", False), plant)
    io.write_json(tdir / "geometry.json", {"sweep": geo, "chosen": full, "r2": r2, "candidates": cands})
    pipeline.save_eval(tdir / "frontier.npz", out["res"])
    io.write_json(tdir / "table.json", out["table"])
    io.write_json(tdir / "margin.json", mg)
    io.write_json(tdir / "patching.json", out["patching"])
    io.write_json(tdir / "planted.json", plant)
    plotting.save(
        report.kappa_figure(geo, r2, subtitle=f"{spec.model} | {name} | {len(h.rows)} rows",
                            note=f"{name}/geometry.json; sweep nulls {p['n_null_sweep']} draws"),
        tdir / "kappa_by_layer",
    )  # fmt: skip
    fr = analysis.frontier(held, p["kl_axis"])
    plotting.save(
        report.frontier_figure(fr, budgets, axis=p["kl_axis"], subtitle=f"{spec.model} | {name} | layer {layer}",
                               note=f"{name}/frontier.npz"),
        tdir / "frontier",
    )  # fmt: skip
    simplex = simplex_check(ctx, items, p["simplex"], pool) if p["simplex"] else None
    if simplex is not None:
        io.write_json(tdir / "simplex.json", simplex)
    return {
        "h": h,
        "out": out,
        "geo": geo,
        "full": full,
        "layer": layer,
        "budgets": budgets,
        "analysis": ana,
        "summary": {
            "layer": layer,
            "rule": chosen["rule"],
            "pick_kl": chosen["pick_kl"],  # the rule's KL: the dev anchor, else 0.2 nats (review 6)
            "pick_secondary": chosen["secondary"],  # the rule at 0.05 nats: reported, never used
            "candidates": cands,
            "min_layer": p["min_layer"],
            "k": out["k"],
            "n_rows": len(h.rows),
            "n_items": len(items),
            "levels": {
                "train": h.split["train_levels"],
                "heldout": h.split["heldout_levels"],
                "extrap": h.split["extrap_level"],
            },
            "period": p["period"],
            "geometry": {
                k: full[layer][k]
                for k in (
                    "verdict",
                    "kappa",
                    "kappa_ci",
                    "kappa_whitened",
                    "p",
                    "probe_r2",
                    "n_rows",
                    "n_items",
                    "line_plus_hinge",
                )
            },
            "n_null": p["n_null"],
            "analysis": ana,
            "patching": out["patching"],
            "planted": {
                s: {k: v for k, v in d.items() if k != "patching"}
                | {"beyond_random": (d["patching"] or {}).get("beyond_random")}
                for s, d in plant.items()
            },
            "anchor_kl": out["anchor_kl"],
            "kl_axis": p["kl_axis"],
            "margin": mg,
            "positive_control": positive,
            "bootstrap": {"cluster": p["cluster"], "strata": p["strata"]},
            "dropped_reads": h.dropped_reads(),
            "gating": bool(p["gating"]),
            "gate_A": gate,
            "simplex": None if simplex is None else {"injection": simplex["injection"], "n_rows": simplex["n_rows"]},
        },
    }


def write_explorer(spec: JobSpec, tok: Any, run_dir: Path, name: str, t: dict[str, Any], disc: dict | None) -> None:
    """<task>/explorer.html (discreteness panel empty until that step has run)."""
    p, out = t["ctx"].p, t["out"]
    held = analysis.subset(out["res"], out["heldout_levels"])
    bname = analysis.primary(t["budgets"], p["primary_budget"])
    gate = t["summary"]["gate_A"]
    data = report.explorer_data(
        meta={"model": spec.model, "task": name, "layer": t["layer"], "job": spec.id, "budget": bname},
        examples=report.examples(tok, out["rows"][: p["n_examples"]], "test"),
        geometry_panel=report.geometry_panel({**t["geo"], **t["full"]}, t["layer"], t["h"].split["train_levels"]),
        res=held,
        analysis=t["analysis"],
        budget=bname,
        table=out["table"],
        patch=out["patching"],
        disc=disc,
        decision={
            "rule": spec.decision_rule,
            "result": f"verdict {gate}",
            "verdict": "PASS" if gate["passed"] else "FAIL",
            "links": {"job spec": f"jobs/{spec.exp}/{spec.id}.yaml"},
        },
        axis=p["kl_axis"],
    )
    pages.explorer(run_dir / name / "explorer.html", f"{spec.model}: {name} (Gate A)", data)


def gate_note_text(spec: JobSpec, summary: dict[str, Any], outcome: str) -> str:
    """The Gate A note draft from the per-task summaries."""
    numbers = []
    for name, s in summary.items():
        g = s["geometry"]
        numbers += [
            (
                f"{name}{'' if s['gating'] else ' (not gating)'}: kappa at layer {s['layer']} (tasks.{name}.geometry)",
                f"{g['kappa']} CI {g['kappa_ci']} -> {g['verdict']} (p_curve {g['p']['curve']}, p_linear "
                f"{g['p']['linear']}, {s['n_null']} null draws, n={g['n_rows']} rows / {g['n_items']} items)",
            ),
            *[
                (
                    f"{name}: off-line swap on top of affine minus norm-matched random {w} (tasks.{name}.patching)",
                    report.fmt(s["patching"].get("sufficiency", {}).get(f"offline_minus_random_{w}")),
                )
                for w in ("inside", "outside")
            ],
            *[
                (
                    f"{name}: planted {sp} (tasks.{name}.planted.{sp})",
                    f"{d['verdict']} kappa {d['kappa']} CI {d['kappa_ci']}, patch beyond random {d['beyond_random']}"
                    f" -> {'pass' if d['passes'] else 'FAIL'}",
                )
                for sp, d in s["planted"].items()
            ],
            (f"{name}: reads dropped, token past the read character (tasks.{name}.dropped_reads)",
             str(s["dropped_reads"]["total"])),
            (f"{name}: positive control, affine vs curve at {s['positive_control']['budget']} and the pooled margin "
             f"{s['positive_control']['margin']:.4g} (tasks.{name}.positive_control)", str(s["positive_control"]["verdict"])),
        ]  # fmt: skip
        if s.get("simplex"):
            inj = s["simplex"]["injection"]
            numbers.append((f"{name}: Simplex count injection (tasks.{name}.simplex.injection; theirs 0.972 at c* 84)",
                            f"peak {inj.get('peak')} at c* {inj.get('argmax_c')}, clean {inj.get('clean')}, "
                            f"random {inj.get('random_at_peak')}"))  # fmt: skip
    return report.gate_note(
        spec,
        title="Gate A (known curves, planted lines and arc)",
        numbers=numbers,
        figure=", ".join(f"{n}/kappa_by_layer.html" for n in summary),
        outcome=outcome,
        dumbest=[
            (
                "The planted line passes only because it is weaker than the real code.",
                "planted codes carry the real centroids' between-level variance (analysis.planted_line).",
            ),
            (
                "The test cannot see a mild bend, only gross ones like the months circle.",
                f"a planted arc (kappa {summary and next(iter(summary.values()))['planted'].get('arc', {}).get('kappa')}) "
                "in the same activations must be called curved.",
            ),
            (
                "The layer was chosen where the line (or the curve) looks best.",
                "layer rule on dev items and training levels only (R^2 x the better arm's efficacy).",
            ),
        ],
    )


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    base = pipeline.params_of(spec, {**pipeline.DEFAULTS, **DEFAULTS}, pipeline.SMOKE)
    seed = spec.seeds[0]
    model, tok, mspec = models.load(spec.model)
    pool = pipeline.Pool(int(base["workers"]))
    tasks: dict[str, dict[str, Any]] = {}
    for name, overrides in base["tasks"].items():
        pipeline.check_keys(overrides, base, f"params.tasks.{name}")
        p = {**base, **overrides, "task": name}
        if name == "linepos":
            p["task_params"] = {
                **p["task_params"],
                "paths": [str(x) for x in fetch_books(base["books"], base["cache_dir"])],
            }
        items = pipeline.task_items(name, p["task_params"], p["where"], seed)
        ctx = pipeline.Ctx(model, tok, mspec, {it.id: it for it in items}, p, seed)
        if not tasks:
            rows = prompts.make_rows(tok, mspec, items[:4], read=p["read"], max_reads=1)
            io.write_json(run_dir / "self_test.json", passes.self_test(model, tok, rows, models.n_layers(model) // 2))
        tdir = run_dir / name
        tdir.mkdir()
        tasks[name] = {**run_task(name, ctx, items, tdir, spec, pool), "ctx": ctx}
    pool.close()
    summary = {name: t["summary"] for name, t in tasks.items()}
    gating = [s for s in summary.values() if s["gating"]]
    passed = all(s["gate_A"]["passed"] for s in gating) if gating else None  # None: a code check, nothing gates
    result = {"tasks": summary, "gate_A": {"passed": passed, "gating": [n for n, s in summary.items() if s["gating"]],
                                           "rule": spec.decision_rule}}  # fmt: skip
    result["discreteness"] = {name: {"status": "pending"} for name in tasks}
    io.write_json(run_dir / "summary.json", result)  # before discreteness: a failure there cannot lose the run
    outcome = "; ".join(f"{n}: {s['gate_A']}" for n, s in summary.items())
    outcome += f" -> {'no gating task (a code check)' if passed is None else 'PASS' if passed else 'FAIL'}"
    (run_dir / "gate_note.md").write_text(gate_note_text(spec, summary, outcome))
    for name, t in tasks.items():
        write_explorer(spec, tok, run_dir, name, t, None)
        try:
            disc = pipeline.discreteness_dev(t["ctx"], t["h"], t["layer"], t["out"]["fit"])
            result["discreteness"][name] = {"status": "ok", **{k: disc[k] for k in ("verdict", "dtype", "n_rows")}}
            write_explorer(spec, tok, run_dir, name, t, disc)
        except Exception as e:  # the gate's numbers are already on disk
            log.warning(f"{name}: discreteness step failed: {type(e).__name__}: {e}")
            disc = {"error": f"{type(e).__name__}: {e}"}
            result["discreteness"][name] = {"status": "error", "error": disc["error"]}
        io.write_json(run_dir / name / "discreteness.json", disc)
        pc, d = result["tasks"][name].get("positive_control") or {}, result["discreteness"][name].get("verdict")
        if pc:  # discreteness beside the curve verdict (review 4), never gating
            pc["discreteness"] = d or "discreteness n/a"
            pc["label"] = (
                f"{pc['verdict']} ({pc['discreteness']})" if pc.get("verdict") == "curve better" else pc.get("verdict")
            )
    io.write_json(run_dir / "summary.json", result)
    log.info(outcome)
