# AGENTS.md

Curve or line? Can one residual direction set a graded, safety-relevant quantity to a held-out, in-between level, and
where it can't, is the quantity curved or a switch? Solo project (Zach). Which doc is for what: the table in
[README.md](README.md). Only [VERIFIED.md](VERIFIED.md) counts as established.

Read docs/LESSONS.md before starting work; each line is a past mistake.
@docs/LESSONS.md

Write to the records: docs/LOG.md (dated entries, newest first), docs/DECISIONS.md (one line per decision in force:
decision, why), docs/LESSONS.md (one line per mistake, as the rule that would have prevented it). Docs state the
current design only; history lives in git.

## Roles
- Agent: implement, run, report in the format below. Write code on CPU; Zach runs the box.
- Zach: designs experiments, picks baselines and controls, approves job specs, reads raw examples, recomputes
  headlines (verification/), interprets. If you think a design is wrong, say so, propose an alternative, and wait.

## Environment
- Python: the uv project env only (`uv run ...`; `uv add ...` for dependencies). Never pip into the main env. vLLM
  lives in `.venv-vllm/` (`make install-vllm`) and talks to the main env only through JSONL files.
- New box: `bash infra/setup_box.sh`. Before finishing any change: `make check`. If models, chat, hooks or generate
  changed, also `make test-model` on the box (real tokenizers, Qwen3.5-0.8B).
- Models: `curveline.models.MODELS`, revisions pinned in `configs/revisions.json` by `make prefetch MODEL=...`.
  Change a pin only with `--repin` and say so in the next job spec. One large model on the GPU at a time.
- Reasoning is off everywhere. Steered generation goes through HF hooks only (`curveline.hooks`); vLLM is for
  unsteered sampling.

## Experiments
- One experiment = `scripts/expNN_name.py` with `main(spec, run_dir)`; one job = `jobs/expNN_name/<id>.yaml`
  (docs/SPEC.md lists the fields). Commit the spec before the run; the runner refuses a dirty tree or an uncommitted
  spec. `make smoke JOB=...` first (cache/smoke/), then `make run JOB=...` (tmux, log/).
- A spec with `explore: true` (never confirmatory) runs from a dirty tree into `runs/explore/`, with its git status and
  diff saved beside the manifest. Explore runs and kernels inform the design; they never gate and never back a claim.
- Explore kernels (docs/RUNBOOK.md, "Exploring interactively"): a one-line prediction before each question's first
  cell; one checkpoint card per question, then Zach's go / redirect / stop; `kernel rerun` from the top before
  anything from a kernel informs a frozen spec; refusal kernels are `--local-only`.
- Runs land in `results/<exp>/<stamp>_<id>/` with manifest.json written before main() and done.json after. Never
  overwrite, hand-edit or delete results; a re-analysis goes in a new folder.
- Jobs share the GPU only through the lanes runner, by each spec's declared `gpu_gb` (peak GiB; 0 for CPU stages).
  Size `gpu_gb` from an earlier run's `done.json` `gpu_peak_gb`, with a few GiB to spare.
- **Never edit an approved job spec, VERIFIED.md or verification/.** To change a plan, append a dated note to the
  spec's `deviations:`, written before confirmatory numbers are seen.
- Always run the controls Zach specified; if none was specified, stop and ask. Every steer gets random directions
  calibrated to the same KL budgets; every arm runs through the same hook, layer and positions (docs/PIPELINE.md, "The
  arms").
- Fit centroids, PCA, splines and step maps on training levels only; assert held-out ids are absent from every fit.
  The layer comes from the pre-registered rule on dev rows, then stays frozen. Never tune against the confirmatory
  metric.
- Hook sanity first in every run that steers (`hooks.self_test`: identity edit bit-identical, known injection read
  back), saved in the run dir. Measure damage (collateral KL) before any effect.
- Fixed-seed raw examples (about ten per claim) are chosen before results exist (`pages.examples_page`); the explorer
  (`pages.explorer`) comes after the gate passes.
- Numbers live in run files. Never type a result number into prose: quote the file and key it came from.

## Report format (end of every run)
```
EXP <id> @ <commit> | model <key>@<revision> | n=<n> | seeds=<list>
Claim tested:
Headline: <metric> = <value> [CI]   Baseline: <value> [CI]   Control: <value> [CI]   Collateral KL: <value>
Decision rule applied: <rule from the spec> -> <outcome>
Deviations: <dated notes from the spec, or none>
Figures / pages:
Three dumbest ways this could be wrong: 1) ... checked? 2) ... checked? 3) ... checked?
For Zach to verify: <run files, rows, number to recompute>
Status: UNVERIFIED until Zach adds it to VERIFIED.md
```
Quote the run log (the done.json status and the tail of log/<session>.log) when you report.

## Evidence norms
- Recomputed rates > plotted curves > judge scores. Label any judge or guard-model score as such.
- Likelihoods before samples; report per-item distributions and the share of items moved the wrong way.
- Interventions at matched KL; report collateral damage next to the effect.
- "Line enough" needs the TOST interval inside the SESOI; "curve better" needs the lower bound past it. Neither is a
  reportable outcome too. A null with a working control is a result.
- Random examples by fixed seed, stated as such.

## Git and writing
- Commit when a figure exists (job id in the message) and again when verified; one line:
  `<job id>: <what> (<who/when>)`. No force-push; no amending pushed commits. Push only after Zach's OK.
- Drafts only. Never state a result as established unless it is in VERIFIED.md. No filler.
