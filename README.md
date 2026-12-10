# Curve or line?

Can one direction in a model's residual stream set a graded, safety-relevant quantity — tool calls left, list items
left, words left, beats left in a bar, confidence, refusal firmness — to a chosen **held-out, in-between** level?
Where it can't, is the quantity curved, and does steering along the curve fix it?

Solo project by Zach Perlman. Status: code written and tested on CPU (tiny random models); no GPU results yet.

## Which doc for what
Pick your purpose and read down its list in order. Times are rough reading times.

| Purpose | Read, in order | Time |
| --- | --- | --- |
| (a) The question in 30 minutes | 1. this page, the paragraph above; 2. [PIPELINE](docs/PIPELINE.md) "The idea, bottom-up" and its word list; 3. PIPELINE "What exp13 answers" and "The arms"; 4. [SPEC](docs/SPEC.md) "Current state at a glance"; 5. [DECISIONS](docs/DECISIONS.md), the review 8 lines | 30 min |
| (b) The pipeline end to end | 1. PIPELINE "The flow" and stages 1-8; 2. PIPELINE "Phases"; 3. [RUNBOOK](docs/RUNBOOK.md) "Sessions in detail"; 4. the first lines of `configs/plans/*.yaml`; 5. SPEC "Layout and ownership" and "Experiment scripts" | 45 min |
| (c) Run day 1 | 1. RUNBOOK "The path" (the off-repo pieces, W0, Day 1); 2. RUNBOOK "Reading day 1"; 3. RUNBOOK "Sign-offs"; 4. the header of `scripts/box.sh`; 5. `configs/plans/day1.yaml` and `day1_gemma.yaml`; 6. RUNBOOK "Day-1 checks" | 40 min, then 4.3-6.5 h on the box |
| (d) How a verdict is reached, down to the code | 1. PIPELINE "What exp13 answers"; 2. SPEC "Decision" (under "Decisions already made"); 3. `src/curveline/analysis.py`: `dial`, `combine_dial`, `explanation`, `sensitivity`, `precheck`, `oracle_closes`, `hits_target`, `margin`, `in_between`; 4. `src/curveline/stats.py`: `decide`, `tost`, `cluster_bootstrap`; 5. `scripts/exp13_analyze.py`; 6. `tests/test_known_truth.py` (worlds whose answer is known) | 2 h |
| (e) Verify a result yourself | 1. [VERIFIED](VERIFIED.md) "How to read" and "How to add a card"; 2. [verification/README.md](verification/README.md) (the rules and the script template); 3. the run's job spec: `decision_rule`, `deviations`; 4. the run dir: `manifest.json`, `summary.json`, `gate_note.md`, `examples.html`; 5. [AGENTS](AGENTS.md) "Report format" and "Evidence norms" | 1 h per card |
| (f) Change or add an arm or a rung | 1. PIPELINE "The arms"; 2. SPEC "steer.py", "tasks/base.py" and the "Arms" decision; 3. `src/curveline/steer.py` (`ARMS`, `arm_fn`) and `pipeline.extra_arms`; 4. one spec chain, e.g. `jobs/exp12_steer/budget_qwen36_pick.yaml`, and `tests/test_spec_twins.py`; 5. AGENTS "Experiments"; 6. `tests/test_known_truth.py` (add a world), then one line in DECISIONS | 1.5 h |

You can skip the Gemma-4-31B-it job specs: `tests/test_spec_twins.py` checks that each mirrors its Qwen3.6-27B twin
apart from a listed set of keys (GPU memory, the question's model wording, Gemma's layer count, ...).

Records: [DECISIONS](docs/DECISIONS.md) (one line per decision), [LOG](docs/LOG.md) (dated research log),
[LESSONS](docs/LESSONS.md) (one line per past mistake), [RELEASE](RELEASE.md) (what may be released).
`docs/history/` is frozen (INTERFACE_NOTES, the research report, the old EXPERIMENTS wiring spec, the style digest):
how the design got here; where it differs from SPEC, SPEC wins. GPU hours and money: the RUNBOOK's "Time and cost"
table, the single source for cost.

## Rules
Agents and humans follow [AGENTS.md](AGENTS.md): manifest before every run, results never overwritten, approved
specs never edited (dated deviations instead), and nothing counts as a result until it is in VERIFIED.md. Explore runs
(runs/explore/) inform the design; only committed, pre-registered runs (results/) back a claim.

## Licence
MIT. Datasets and models keep their own licences (see [RELEASE.md](RELEASE.md)); TheSession, IrishMAN, ABC-Eval and
Essen ABC data are not used. Raw refusal completions are never committed or released.
