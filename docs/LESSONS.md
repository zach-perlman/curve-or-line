# Lessons

One line per past mistake, as the rule that would have prevented it: `- <date>: <rule>; <what happened>.` Read before
starting work (AGENTS.md). Keep it under 40 lines: merge related lines, and drop one once code or a test enforces it.

## Design and statistics
- 2026-12-09: Simulate a gate's pass rate on CPU (flat, graded, noisy) before trusting it; the first Gate B rule and the ladders' 0.02 monotone tolerance almost never passed real graded effects.
- 2026-12-10: Feed every new metric or gate a known-bad arm (a deliberately biased line, snap) and a world whose answer is known, and check it fails; per-row distance to the level's mean target let a line biased by twice the margin pass, and only a toy curved world showed the misaimed-line check measured the line, not the metric.
- 2026-12-10: Test a pooled statistic per subgroup when subgroups can pull in opposite directions; one pooled dial test passed a line whose rows from r = 1 were still short (~2.4 levels, an estimate from arithmetic, not a run), cancelled by rows from above.
- 2026-12-10: Measure damage on something the effect can't move by itself (later tokens, neutral prompts); KL at the readout token mostly re-measured the readout it was matched against.
- 2026-12-10: Keep switch-like levels out of line and curve fits; r = 0 ("no calls left") was a training level and bent the line next to a held-out level.
- 2026-12-10: When two design variables move together, estimate each with the other held fixed; calls left and calls made moved almost in lockstep on N 9-12, and later the stated budget and calls left moved one-for-one within a twin base.
- 2026-12-10: Give the line baseline the same information as the curve (all training levels, same rows); a top-half minus bottom-half direction never used level 4 while the spline used every level.
- 2026-12-10: Never let a step choose a setting on the rows it is then scored on; the curve's dimension was read off the dev bases the pick then scored.
- 2026-12-12: Derive a design's rational policy from the exact prompt wording, including what stays possible after the last call and whether the action can wait; the draft's "scan iff r > B/2" broke under its own close rule, and a verify that could wait made the fixed check's rate zero at every r.
- 2026-12-12: Build a gate's simulated agents from the code's own value functions (budget.scan_value), never a retyped formula, and include a decisive agent; scan_soft used an uncapped 2r/B - 1, so budget_design_compare's r:inv leg passed in tests while an exact EV agent failed it, and the row mid-range leg failed every sharp agent.
- 2026-12-10: Print every readout target's tokenization under both tokenizers before trusting a first-token readout; Qwen glues "=" to some tool names, and p_check read "=" on three tools.

- 2026-12-12: Give every leg of a choice rule the same controls, not just the slope leg; ev_follow passed under the stop_only control on Qwen3.6-27B's budget design comparison run, because the share reacted to the stated scan size B, which dV moves with.

- 2026-12-12: Pre-register a gate's direction only where the direction itself rules out a named confound, and say which; Gate B required the EV model's rising direction, and Qwen3.8-27B's competing check fell steeply with r under both counters with flat controls, a budget-specific dial the rule could not pass until it was made sign-agnostic after seeing exploratory data.

- 2026-12-12: Calibrate every leg of a check against the same measured noise floor, edited conditions as well as clean rows; the cache check's edited |dKL| kept a fixed 5e-5 while the clean gate used the floor, so both Qwen 27B models failed far below their own rounding floor although the cache is exact in fp32.

## Code
- 2026-12-10: When a later step re-decides a verdict, pass it every earlier gate's result; the sampled-check override dropped two gates' results and turned "metric blind" into "line enough".
- 2026-12-10: Select per-condition arrays by their shape, not by a hand-kept list of names; the list missed the collateral KL, so some arms read other conditions' damage.

## Docs
- 2026-12-10: Write docs as the final state, with history in git; docs grown by patching quoted four cost totals that disagreed and two sets of held-out levels.
- 2026-12-09: In any doc, state only what merged code does; a plan page called three unbuilt values "Changed".
- 2026-12-10: Check each cited claim against the source text before it goes into a doc; one plan section had most claims overstated or wrong (an ablation result quoted as steering).
- 2026-12-10: Run `date` before writing a date; a night's work was labelled 11 Dec while it was still 10 Dec.

## Tools
- 2026-12-09: Write files with the Write/Edit tools, not shell heredocs; a broken heredoc ran plan lines as box.sh commands against a stale host.
- 2026-12-09: In a worktree, run pyright with `--pythonpath <repo>/.venv/bin/python`; without it, imports fail and report false errors.
- 2026-12-10: Run at most ~4 test suites at once on the VPS, and rerun an OOM-killed test alone before calling it a failure; an explore-kernel test died under memory pressure.
- 2026-12-10: Before merging parallel branches that change a shared constant, grep the tests for the old value; two tests still expected held-out levels 1 and 4.
