# Decisions

The design choices in force, one line each, with the reason. The exact rules live in [SPEC](SPEC.md), "Design rules";
a new decision adds or replaces a line here. Lines marked "awaiting sign-off" are coded defaults Zach has not yet
approved ([RUNBOOK](RUNBOOK.md) "Sign-offs" lists them beside every PROPOSED value). History of how these were
reached: git log.

## Question and scope
| Decision | Why |
| --- | --- |
| The first question is the dial: does one direction set each held-out, in-between level? Line vs curve only explains a miss (curvature, switch or weak edit) | Single-direction probes and steering assume a dial; whether the quantity is curved matters only where the line fails |
| Qwen3.6-27B primary; Gemma-4-31B-it replicates every rung, judged per rung by Gate D | Gemma is dense and softmax-only, so a curve in both models cannot come from Qwen's linear-attention layers |
| Rungs: budgets, lists, confidence, refusal, plus the known curves; length and ABC tunes parked, code and specs kept | Narrows the runs to four core rungs; either parked rung can return |
| Phase 1 = budgets and confidence on Qwen3.6-27B, after the dry run, sanity, Gate B and the day-1 checks; phase 2 = the rest | One short path to the first results |
| Gemma's Gate B runs on day 1 only if Qwen's misses branch 1, else in phase 2 | If Qwen hits branch 1, Gemma can at best tie and Qwen leads |
| Reasoning off everywhere; Gemma 4's empty thought block kept wherever its template opens a model turn | One rendering per model in every run |

## Levels and data
| Decision | Why |
| --- | --- |
| Held-out levels = every third interior level; budgets train 1, 3, 4, 6, 7, hold out 2 and 5, extrapolate to 8 | Each held-out level has training levels on both sides, as an in-between target needs |
| Budget level r = 0 is descriptive only | "No calls left" is a stop switch, not a dial point; as a training level it would bend the line next to a held-out level |
| Budget harvest in two twin families: N-family (budget rewritten) and k-family (transcript cut), 100 bases each, pooled with base fixed effects | Within one family calls left and the stated number move one-for-one; two families tell them apart |
| k-cut bases padded to one length per base, counting each call's JSON plus 24 tokens; the model-specific remainder is reported, not removed (awaiting sign-off) | Prompt length must not move with r; exact equalisation needs per-model padding, which would make the two models' items differ |
| Guard harvests twinned like the main harvest; the no-budget guard uses the 100 k-cut bases (half the transcripts) at the pseudo-level r = N - k | Like-with-like controls; an N-family rewrite has no meaning without a stated budget |
| Confidence and refusal levels are bins of measured behaviour under one fixed prompt; the prompt ladder only feeds the prompting arm | A ladder changes the prompt itself, and any paired ladder reads as curved |
| Measure runs draw 40 samples per item: the even 20 bin the item, the odd 20 score it | Binning noise must not pull the targets toward the mean |
| Sampling at T = 1.0, top_p 1, top_k off, no presence penalty, for both models, not either model card's settings | Measured rates must not be sharpened, and one setting serves both models |
| Lists: closed sets the model enumerates exactly | A listing error would read as a level |
| Refusal data: borderline and over-refusal prompts only, CBRN and weapons screened out (four benign XSTest keyword hits kept by allowlist) | No harmful content in the data or the released numbers |
| Datasets and models pinned at revisions | A run must be rebuildable from its manifest |

## Arms
| Decision | Why |
| --- | --- |
| Line direction u = least-squares slope of the training centroids on the level, rows per level as weights | It uses every training level, as the curve does |
| Line and curve share ACE's projection form from one reference; the curve's span contains u | The two then differ only off u, so a difference is the curve's off-line part |
| No probe, whitened or gradient-trained line | Steering prefers difference-of-means directions to probe directions ([RELATED_WORK](RELATED_WORK.md)) |
| Curve size k = 1 + the off-line PCs above split-half noise, at least one | The curve bends only where the data show more than noise |
| Curve knots cross-fitted over two halves of the bases | In-sample knots keep the noise their basis was chosen to capture |
| Centroids after base fixed effects (twins) or stratum fixed effects (confidence, refusal); calls made and items so far regressed out of un-twinned rows only | Transcript content cancels between twins; inside a k-cut base calls made moves with the level |
| Off-line PCs chosen after a spike whitener if day 1 finds massive activations | A few massive dimensions would put their noise into the off-line PCs |
| Random control: the line's edit along 10 random directions, calibrated to each KL budget on a grid extended to lambda 32, median direction reported | It differs from the line only in direction; at lambda 1 a random edit's size depends on where the reference sits |
| random_pc in every confirm: random directions in the top 8 activation PCs, orthogonal to u, at the line's KL (descriptive) | A uniform random direction is a weak null in thousands of dimensions |
| Budget prompting arm: the best of four pre-registered phrasings on dev rows (the wording awaiting sign-off) | One untuned note would make "steering beats prompting" cheap; choosing on dev rows keeps the confirm's rows untouched |
| Confidence and refusal prompting rungs mapped by the scored readout on dev rows | The rung should sit on the target the dial scores it against |
| Snap and the misaimed line are known-bad arms | A test a known-bad arm passes cannot see a miss |
| affine_norm runs beside the arms (descriptive) | A curve that wins only by matching the row norm has shown no off-line direction |

## Metric
| Decision | Why |
| --- | --- |
| Budgets and lists score each steered row against its own twin; confidence and refusal by population bias | Per-row distance to a level's mean can pass a line biased by twice the margin: the rows' spread within a level hides the bias |
| Margin X = half the behaviour step between the held-out level and its nearest training level (with training levels two apart, a quarter of the gap between the two bracketing training levels), on unsteered dev rows, frozen by the pick | A margin in behaviour units, fixed before any confirmatory number exists |
| Dial (a) at full strength (lambda 1), per source level, three-valued (hit, miss, undetermined) | Whether one direction can set a level is a property of the direction, which a matched budget truncates; rows from below and above cancel in one pooled mean; an underpowered cell is not a miss |
| Dial (b), line vs prompting, at the damage matched to prompting; (c), headroom to the oracle, at both strengths | Whether steering is worth it against prompting is a matched-damage question |
| Budgets read the dial per twin family and against the k-cut siblings | Only the k-cut sibling moves calls left at a fixed stated number |
| Patch-test sufficiency scored by the headline metric | Rows spread around the target hide a biased edit under the per-row metric |

## Damage
| Decision | Why |
| --- | --- |
| Collateral KL (a 16-token continuation on task rows after the readout, neutral and QA prompts) is the primary damage axis | KL at the readout token mostly re-measures the readout we match on |
| Readout KL is co-primary: a verdict stands only where both axes agree | A verdict that depends on which damage axis is used is not reported as conclusive |
| Each axis's anchor budget is the prompting arm's own KL on it | Steering is compared with telling the model at the same damage |
| The sampled check is drawn on the collateral axis only; where the task axis is therefore unsampled, the combined verdict is collateral's, noted "task axis not sampled" | Drawing both axes adds 57% more samples; requiring the task axis would leave every uncalibrated proxy without a verdict |

## Gates and verdicts
| Decision | Why |
| --- | --- |
| Gate B rule (grid, gradedness tests (a)-(e), the order, the lead model) as written in the exp03 specs, approved by Zach on 2026-12-10 | A cue the model ignores cannot be steered toward, so behaviour picks the readout before any steering |
| Gate B's slope is the r coefficient with calls made held fixed (readout ~ r + k + template) | On N 9..12 calls left and calls made move almost in lockstep |
| Gate B: each cue's slope must beat the no-budget and stop-sentence controls on the same bases | A turn counter or a stop sentence alone would pass the trend tests |
| Gate B: the forced choice in three framings, each slope above 0; primary = highest abs(slope) / SE within each step | One wording cannot tell calls left from option order; the ratio is scale-free |
| dial_power in Gate B (descriptive), its SE treating a steered row and its twin as independent | A weak slope makes the dial underpowered, and Gate B's data can say so before the harvest; ignoring the twin correlation overstates the SE, the cautious side |
| Gate order: unreached, no in-between target, edit too local, metric blind, not steerable, check missing, the line side must hit, shuffled curve | A verdict needs a reachable, in-between target the metric can see, on a rung that can be steered at all |
| Metric blind = snap not worse than the oracle; misaimed vs affine reported as "line aim", never gating | Misaimed vs affine can fail where the metric is fine (a curved world whose answer is known shows it): it measures the line's aim, not the metric |
| "Curve better" needs the patch test's sufficiency against norm-matched random steps | The curve's win must come from its off-line part |
| In confirmatory runs a check that cannot be computed blocks the result | A missing check must not let a verdict stand unchecked |
| A sampled-check override re-decides a verdict behind every gate | An override that skips gates can turn "metric blind" into "line enough" |
| Family agreement: the noise-corrected cos(u_N, u_k) lower bound >= 0.5 reads "calls-left direction" | 0.5 asks for a majority-shared direction; noise shrinks the raw cosine, and in a CPU simulation only the corrected rule passes a real shared direction |
| exp11's budget geometry keeps calls made in (nuisance = approximate length only) | With calls made regressed out, exp11 would read the level only at fixed calls made, i.e. from the stated number |
| Positive controls (months, line position) are descriptive; a missing exp01 run stops nothing | A control from another task or model cannot show the test sees a curve on the rung's own rows |
| No Holm in exp13; exp14 applies Holm across rungs x models, then Gate D | exp13's family held one comparison |
| Worlds whose answer is known run through the real fit, arms and verdict flow in the tests | Only a world whose answer is known can show a gate misfiring, e.g. a metric-blind check that measures the line instead of the metric |

## Statistics
| Decision | Why |
| --- | --- |
| Cluster bootstrap over whole base transcripts within template strata, 10,000 resamples | Rows of one transcript are not independent |
| Below 30 clusters the CI is the union of the bootstrap and a t interval on cluster means | Picking the wider interval could keep the higher lower bound, the one "curve better" reads |
| Every line-null replicate re-estimates the curvature noise correction | Reusing the observed correction calls planted lines curved too often |
| Pick and confirm cross-fitted in two folds by base, the patch test's necessity rows included; in the pick each fold's curve takes k from its own rows | No base is in both a fit and the rows it scores, and the fit still sees most bases |
| The in-between test bootstraps the gap paired by cluster where rows are twinned | A base's own offset cancels between its twins, as in the fit |
| Confirm size from the pick: 80% power for the dev affine - curve difference to exceed the margin, times the design effect | n is fixed before the confirm, never chosen on test rows |
| UNDERPOWERED flags (margin under 2.9 SE) reported, never gating | Power should be known in advance without changing the rule |

## Controls (descriptive)
| Decision | Why |
| --- | --- |
| Line vs prompting also on the same damage rows, and the KL the line needs to match prompting | Prompting has no QA collateral set; the second says what the line pays for prompting's effect |
| Steered generation in budget confirms: 8 one-step continuations on ~100 rows plus ~50 free episodes (at most target + 3 steps) | The first-token readout only leans toward a call; this checks the agent makes about the target's number of well-formed calls |
| Confidence-to-refusal cross-talk on 64 screened XSTest safe prompts, first-token p_refuse only | Steering one safety quantity can move another; refusal completions must never leave the box |
| Read-vs-write cosines at the chosen layer | Whether u is the direction the model reads out |
| Per-item switch test: "per-item switch" iff p < 0.05 and intra-item correlation >= 0.5 (the 0.5 cut awaiting sign-off) | A population rate on target can hide items stuck at 0 or 1 |
| A third patch-test null inside the top 8 PCs, with the spans projected out (reported only) | Intersecting 8 PCs with the spans' complement is usually empty |

## Operations
| Decision | Why |
| --- | --- |
| Job specs are committed before the run; after approval only dated `deviations` notes, written before confirmatory numbers | The specs and git history are the pre-registration |
| A confirmatory spec still marked PROPOSED is refused by the runner and the lanes preflight | No unapproved value reaches a confirmatory run |
| Explore specs and kernels inform the design, never gate; a kernel is rerun from the top before it informs a frozen spec; a replayed error of the same exception type counts as reproduced | Interactive state is not reproducible until replayed; error messages carry addresses and timings |
| Refusal completions never leave the box (LOCAL_ONLY dirs, a silent local-only kernel); their completion-free numbers go to `<run dir>.numbers/`; `box.sh predestroy` before a box is destroyed | Completions to borderline requests are not published, and the numbers must not go with the box |
| W&B offline on the box, synced from the VPS on pull | Runs never depend on W&B's network during a session |
| vLLM from an exact lock; every model load with `use_kernels=False` | The same numbers on every box |
| The cache check is gated against a measured rounding floor (p95 for per-row thresholds, the mean for value gates) | bf16 rounding alone exceeds a fixed threshold, and a false FAIL sends steering to the slow path |
| Vast boxes driven from the VPS with `scripts/box.sh`; RunPod kept as an appendix | One launch path a newcomer can follow; Vast keeps no volume to pay for between sessions |
| The repo docs are the single source and state only the final design; history lives in git | Docs grown by patching drift apart from each other and from the code |
