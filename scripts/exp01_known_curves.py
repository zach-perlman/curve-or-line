"""exp01: rung 0 / Gate A. Does the pipeline find the curves already published, and call a planted line straight?

Per task in params.tasks (linepos: characters left in a hard-wrapped line, the Simplex / Gurnee character-count control,
reported for Gemma-2-9B, so other models are replication attempts;
months: month arithmetic, a circle), with the same library functions exp10-13 use (curveline.pipeline):
  harvest every layer -> geometry.analyse per layer (reduced nulls) -> dev CV R^2 -> candidates -> layer rule on dev
  items (affine efficacy at params.pick_kl) -> full nulls at the chosen layer -> arms at held-out levels (readouts
  p_newline / months) -> off-line sufficiency / necessity against random subspaces -> planted lines (even and log
  spacing) injected into the same real activations (rows permuted) -> geometry.analyse and the same patch test.
Gate A, per task (gate_a): the known curve's verdict is "curved" (kappa beats the line-null and the linear-score null)
and not a line plus a hinge at an end level (geometry line_plus_hinge False: the verdict without either end level is not
"line"), AND its off-line sufficiency patch beats random subspaces inside and outside the top PCs (lower 95% bounds
above params.patch_floor, default half the task's margin); on each planted line, neither. The margin per task is
frozen by its pick (spec sesoi {half_gap: f}: f x the mean behaviour gap between neighbouring training levels on
unsteered dev rows). tasks.<t>.positive_control is the primary comparison (affine vs curve, both projections from the
same reference) at the primary budget and that margin: exp13 lets a budget "line enough" stand only if months reads
"curve better" here. Books for linepos:
params.books (Project Gutenberg URLs or local files), cached in params.cache_dir with linepos.strip_gutenberg applied.

Linepos reads whose token runs past the read character (a punctuation token glued to the newline) are dropped and
counted (tasks.<t>.dropped_reads). Bootstrap units per task: params.tasks.<t>.cluster / strata (linepos: template =
source chunk; months: meta.base = the (start, offset) problem).

Writes self_test.json, per task <task>/ (items.jsonl, rows.jsonl, geometry.json, frontier.npz, patching.json,
planted.json, discreteness.json, kappa_by_layer.html, frontier.html, explorer.html), summary.json (gate_A) and
gate_note.md. summary.json, gate_note.md and the explorers are written BEFORE the fp32 discreteness step (the model
cast can run out of memory); its error, if any, goes to discreteness.json and summary.json and never fails the run.
"""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path
from typing import Any

from curveline import analysis, geometry, io, models, pages, passes, pipeline, plotting, prompts, report, steer
from curveline.run import JobSpec, get_logger
from curveline.tasks.base import write_items
from curveline.tasks.linepos import strip_gutenberg

DEFAULTS: dict[str, Any] = {
    "tasks": {},
    "books": [],
    "cache_dir": "data/raw",
    "planted": ["even", "log"],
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
    """Gate A for one task: geometry.analyse at the chosen layer says "curved" and not a line plus an end-level hinge,
    the off-line patch moves behaviour beyond random subspaces, and every planted line passes (neither)."""
    gate = {
        "curved": geo["verdict"] == "curved",
        "no_line_plus_hinge": not geo["line_plus_hinge"],
        "patch_beyond_random": beyond_random,
        "planted_pass": all(v["passes"] for v in planted.values()),
    }
    return {**gate, "passed": all(gate.values())}


def planted(
    ctx: pipeline.Ctx, h: pipeline.Harvest, layer: int, out: dict[str, Any], spacing: str, floor: float
) -> dict[str, Any]:
    """A planted line in the same real activations: its geometry verdict and the same off-line patch test."""
    p, lv = ctx.p, h.levels
    X = analysis.planted_line(h.acts[layer], lv, spacing=spacing, seed=ctx.seed)
    geo = geometry.analyse(
        X,
        lv,
        prompts.cluster_ids(ctx.items, h.rows, p["cluster_by"]),
        reference=h.ref[layer],
        seed=ctx.seed,
        n_null=p["n_null"],
        n_boot=p["n_boot_geometry"],
    )
    s, train = h.split, h.split["train"]
    steer.leakage_check(
        h.ids[train], h.ids[s["heldout"] | s["extrap"]], fit_levels=lv[train], train_levels=s["train_levels"]
    )
    fit = analysis.fit_arms(X[train], lv[train], h.off(layer), k_pca=p["k_pca"], seed=ctx.seed)
    idx = out["patch_idx"]  # the rows the real patch test used
    by, u = out["res"].get("by"), out["units"]
    pat = passes.patching(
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
    return {
        "verdict": geo["verdict"],
        "kappa": geo["kappa"],
        "kappa_ci": geo["kappa_ci"],
        "p": geo["p"],
        "n_null": p["n_null"],
        "n_rows": geo["n_rows"],
        "patching": pat,
        "passes": geo["verdict"] != "curved" and not pat["beyond_random"],
    }


def run_task(name: str, ctx: pipeline.Ctx, items: list, tdir: Path, spec: JobSpec) -> dict[str, Any]:
    """Everything exp10-13 do for one task, in memory, plus the planted lines; returns the task's summary."""
    p, log = ctx.p, get_logger(spec.exp)
    write_items(tdir / "items.jsonl", items)
    h = pipeline.build_harvest(ctx, items)
    prompts.save_rows(tdir / "rows.jsonl", h.rows)
    log.info(f"{name}: {len(h.rows)} rows x {len(h.layers)} layers")
    cl = prompts.cluster_ids(ctx.items, h.rows, p["cluster_by"])
    geo, r2 = pipeline.sweep(h, h.layers, p, ctx.seed, clusters=cl, n_null=p["n_null_sweep"], n_boot=p["n_boot_sweep"])
    cands = analysis.candidates(r2, p["n_candidates"])
    chosen = pipeline.pick(ctx, h, r2, layers=cands, margin_factor=spec.sesoi.get("half_gap", 0.5))
    layer = chosen["rule"]["layer"]
    full, _ = pipeline.sweep(h, [layer], p, ctx.seed, clusters=cl, n_null=p["n_null"], n_boot=p["n_boot_geometry"])
    sesoi = analysis.sesoi_of(spec, chosen["margin"])  # per task: the margin frozen by its pick (readout units)
    floor = pipeline.patch_floor(p, sesoi)
    out = pipeline.confirm(ctx, h, layer, name, floor=floor, budgets=spec.kl_budgets)
    budgets = analysis.budgets_of(spec.kl_budgets, out["anchor_kl"])
    held = analysis.subset(out["res"], out["heldout_levels"])
    ana = analysis.analyse_arms(
        held,
        budgets=budgets,
        sesoi=sesoi,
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
    plant = {s: planted(ctx, h, layer, out, s, floor) for s in p["planted"]}
    gate = gate_a(full[layer], out["patching"]["beyond_random"], plant)
    io.write_json(tdir / "geometry.json", {"sweep": geo, "chosen": full, "r2": r2, "candidates": cands})
    pipeline.save_eval(tdir / "frontier.npz", out["res"])
    io.write_json(tdir / "patching.json", out["patching"])
    io.write_json(tdir / "planted.json", plant)
    plotting.save(
        report.kappa_figure(
            geo,
            r2,
            subtitle=f"{spec.model} | {name} | {len(h.rows)} rows",
            note=f"{name}/geometry.json; sweep nulls {p['n_null_sweep']} draws",
        ),
        tdir / "kappa_by_layer",
    )
    fr = analysis.frontier(held, p["kl_axis"])
    plotting.save(
        report.frontier_figure(
            fr,
            budgets,
            axis=p["kl_axis"],
            subtitle=f"{spec.model} | {name} | layer {layer}",
            note=f"{name}/frontier.npz",
        ),
        tdir / "frontier",
    )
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
            "candidates": cands,
            "n_rows": len(h.rows),
            "n_items": len(items),
            "levels": {
                "train": h.split["train_levels"],
                "heldout": h.split["heldout_levels"],
                "extrap": h.split["extrap_level"],
            },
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
                s: {k: v for k, v in d.items() if k != "patching"} | {"beyond_random": d["patching"]["beyond_random"]}
                for s, d in plant.items()
            },
            "anchor_kl": out["anchor_kl"],
            "margin": chosen["margin"],
            "positive_control": positive,  # exp13 lets a "line enough" stand only if months reads "curve better" here
            "persistence": out["persistence"],
            "bootstrap": {"cluster": p["cluster"], "strata": p["strata"]},
            "dropped_reads": h.dropped_reads(),
            "gate_A": gate,
        },
    }


def discreteness_of(model: Any, tok: Any, t: dict[str, Any]) -> dict[str, Any]:
    """passes.discreteness at the task's frozen layer on a spread of its eval rows (model already in fp32)."""
    p, out = t["ctx"].p, t["out"]
    d = p["discreteness"]
    di = prompts.per_level(prompts.levels_of(out["rows"]), d["rows"], t["ctx"].seed, total=True)
    return passes.discreteness(
        model,
        tok,
        layer=t["layer"],
        fit=out["fit"],
        rows=[out["rows"][i] for i in di],
        ros=[out["ros"][i] for i in di],
        acts=t["h"].acts[t["layer"]],
        per_step=d["per_step"],
        bs=p["bs"],
    )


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
                f"{name}: kappa at layer {s['layer']} (tasks.{name}.geometry)",
                f"{g['kappa']} CI {g['kappa_ci']} -> {g['verdict']} (p_curve {g['p']['curve']}, p_linear "
                f"{g['p']['linear']}, {s['n_null']} null draws, n={g['n_rows']} rows / {g['n_items']} items)",
            ),
            *[
                (
                    f"{name}: off-line minus random {w} (tasks.{name}.patching.sufficiency)",
                    report.fmt(s["patching"]["sufficiency"].get(f"offline_minus_random_{w}")),
                )
                for w in ("inside", "outside")
            ],
            *[
                (
                    f"{name}: planted {sp} line (tasks.{name}.planted.{sp})",
                    f"{d['verdict']} kappa {d['kappa']} CI {d['kappa_ci']}, patch beyond random {d['beyond_random']}",
                )
                for sp, d in s["planted"].items()
            ],
            (f"{name}: reads dropped, token past the read character (tasks.{name}.dropped_reads)",
             str(s["dropped_reads"]["total"])),
            (f"{name}: positive control, affine vs curve at {s['positive_control']['budget']} and the margin "
             f"{s['positive_control']['margin']:.4g} (tasks.{name}.positive_control)", str(s["positive_control"]["verdict"])),
        ]  # fmt: skip
    return report.gate_note(
        spec,
        title="Gate A (known curves, planted lines)",
        numbers=numbers,
        figure=", ".join(f"{n}/kappa_by_layer.html" for n in summary),
        outcome=outcome,
        dumbest=[
            (
                "The planted line passes only because it is weaker than the real code.",
                "planted lines carry the real centroids' between-level variance (analysis.planted_line).",
            ),
            (
                "Any high-variance subspace moves behaviour (subspace illusion).",
                "off-line patches are compared with random subspaces inside and outside the top PCs.",
            ),
            (
                "The layer was chosen where the curve looks best.",
                "layer rule on dev items and training levels only (R^2 x affine efficacy), before full nulls.",
            ),
        ],
    )


def main(spec: JobSpec, run_dir: Path) -> None:
    log = get_logger(spec.exp)
    base = pipeline.params_of(spec, {**pipeline.DEFAULTS, **DEFAULTS}, pipeline.SMOKE)
    seed = spec.seeds[0]
    model, tok, mspec = models.load(spec.model)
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
        tasks[name] = {**run_task(name, ctx, items, tdir, spec), "ctx": ctx}
    summary = {name: t["summary"] for name, t in tasks.items()}
    passed = bool(tasks) and all(s["gate_A"]["passed"] for s in summary.values())
    result = {"tasks": summary, "gate_A": {"passed": passed, "rule": spec.decision_rule}}
    result["discreteness"] = {name: {"status": "pending"} for name in tasks}
    io.write_json(run_dir / "summary.json", result)  # before the fp32 step: a failure there cannot lose the run
    outcome = "; ".join(f"{n}: {s['gate_A']}" for n, s in summary.items()) + f" -> {'PASS' if passed else 'FAIL'}"
    (run_dir / "gate_note.md").write_text(gate_note_text(spec, summary, outcome))
    for name, t in tasks.items():
        write_explorer(spec, tok, run_dir, name, t, None)
    try:
        model.float()  # discreteness in fp32 (bf16 rounding dominates finite differences)
        cast = ""
    except Exception as e:  # recorded below, never fatal
        cast = f"model.float() failed: {type(e).__name__}: {e}"
    for name, t in tasks.items():
        try:
            if cast:
                raise RuntimeError(cast)
            disc = discreteness_of(model, tok, t)
            result["discreteness"][name] = {"status": "ok", "dtype": disc["dtype"], "n_rows": disc["n_rows"]}
            write_explorer(spec, tok, run_dir, name, t, disc)
        except Exception as e:  # the gate's numbers are already on disk
            log.warning(f"{name}: discreteness step failed: {type(e).__name__}: {e}")
            disc = {"error": f"{type(e).__name__}: {e}"}
            result["discreteness"][name] = {"status": "error", "error": disc["error"]}
        io.write_json(run_dir / name / "discreteness.json", disc)
    io.write_json(run_dir / "summary.json", result)
    log.info(outcome)
