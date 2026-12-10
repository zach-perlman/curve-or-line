# Lessons

One line per past mistake, written as the rule that would have prevented it: `- <date>: <rule>; <what happened>.`
Read before starting work (AGENTS.md). Keep it under ~40 lines: merge related lines, and drop a line once code, a test
or a hook enforces it.

- 2026-12-09: Simulate a gate's pass rate on CPU (flat, graded, noisy) before trusting it; the first Gate B and the ladders' 0.02 monotone tolerance passed real graded effects almost never.
- 2026-12-10: Feed every new metric a known-bad arm (a deliberately biased line, snap) and check it fails; per-row distance to the level's mean target let a line biased by twice the margin pass.
- 2026-12-10: Measure damage on something the effect can't move by itself (other tokens, neutral prompts); KL at the readout token mostly re-measured the readout we matched it against.
- 2026-12-10: Keep switch-like levels out of line and curve fits; r = 0 ("no calls left") was a training level and bent the line next to a held-out level.
- 2026-12-10: When two design variables move together, estimate each with the other held fixed; calls left and calls made move almost in lockstep on N 9-12, and both Gate B's slope and the steering direction mixed them.
- 2026-12-10: Give the line baseline the same information as the curve (all training levels, same rows); the direction was a top-half minus bottom-half split that never used level 4, while the spline used every level.
- 2026-12-10: Print every readout target's tokenization under both tokenizers before trusting a first-token readout; Qwen glues "=" to some tool names, and p_check read "=" on three tools.
- 2026-12-09: In any doc, mark a value "Changed" only once its code is merged on main; a plan page called three unbuilt values "Changed".
- 2026-12-10: Check each cited claim against the source text before it goes into a doc; a source check found most claims in one plan section overstated or wrong (one figure was an ablation result quoted as steering).
- 2026-12-09: Write files with the Write/Edit tools, not shell heredocs; a broken heredoc ran plan lines as box.sh commands against a stale host.
- 2026-12-09: In a worktree, run pyright with `--pythonpath <repo>/.venv/bin/python`; without it, imports fail and report false errors.
- 2026-12-10: Run at most ~4 test suites at once on the VPS, and rerun an OOM-killed test alone before calling it a failure; an explore-kernel test died under memory pressure.
- 2026-12-10: Before merging parallel branches that change a shared constant, grep the tests for the old value; two tests still expected held-out levels 1 and 4.
- 2026-12-10: Run `date` before writing a date; a night's work was labelled 11 Dec while it was still 10 Dec.
