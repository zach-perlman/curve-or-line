# Decisions

The design choices in force, one line each, with the reason. Exact rules: [SPEC](SPEC.md), "Design rules". A new
decision adds or replaces a line. "Awaiting sign-off" marks a coded default Zach has not approved yet
([RUNBOOK](RUNBOOK.md) "Sign-offs").

## Question and scope
| Decision | Why |
| --- | --- |
| The main question is whether safety-relevant quantities are dials on a line, on a curve, or switches; the headline rungs are rung 2 (abstention / confidence and refusal); sycophancy under pushback is parked ("Sycophancy"). Refusal's framing: harmfulness may be a graded internal quantity and refusal its thresholded behaviour, dial or switch? (Zach, 2026-12-12) | Abstention is the frontier hallucination axis (Artificial Analysis found (RELATED_WORK "Model choice") Qwen3.6's Omniscience gains came from abstention); sycophancy under pushback ties to persona vectors and to a recent negative result on a linear capitulation direction (sources not yet checked here: RELATED_WORK); the budget rung's link to safety is indirect |
| The dial comes first; line vs curve only explains a miss | Single-direction probes and steering assume a dial; curvature matters only where the line fails |
| Qwen3.8-27B primary; Nanbeige4.3-33B the replication model (dense LlamaForCausalLM, 52 layers, d_model 7168, 66.2 GB bf16, Apache-2.0, in vLLM 0.34; Qwen-style template with enable_thinking=False), judged per rung by Gate D (Zach, 2026-12-12). Specs in place: registry key nanbeige4.3-33b (family "nanbeige": Qwen's turn and tool-call markers), pinned at df919e1e2cf077a22204c78b6c826bf3db18bc08, spec twins of the phase-1 path and of the budget chain (tests/test_spec_twins.py), its plans (session 4; the budget replica, session 8), real-tokenizer checks (model-marked tests) | Independent pretraining (vocabulary 166,912 against Qwen's 248,320); a plain single-residual dense architecture, softmax-only, so a curve in both models cannot come from Qwen's linear-attention layers; a capable model (Artificial Analysis pages, read 2026-12-12 (RELATED_WORK "Model choice"): index 20, equal to Qwen3.8 at xhigh; AutomationBench 53.1% vs Qwen3.8's 48.2%; Terminal-Bench 4.1 29.3% vs 5.6%) |
| Gemma-4-31B-it is the third model, phase 2 (Zach, 2026-12-12) | A weak agent (Artificial Analysis, read 2026-12-12 (RELATED_WORK "Model choice"): index 4; tau3-Banking 14.8% vs Qwen3.8's 48.0%), but still a useful dense, softmax-only contrast; its specs and plans exist, so it can move up if Nanbeige fails its sanity run; it runs the safety rungs only (its budget plans stay in no session) |
| Qwen3.8-27B primary (2026-12-12) | Same architecture as Qwen3.6-27B (64 layers, d_model 5120, the same linear / full attention pattern; the same tokenizer vocabulary and merges), stronger on its card (GPQA Diamond 89.2, Terminal-Bench 2.1 73.0); day 1 had started on Qwen3.6-27B (its budget design comparison run kept as a comparison; Qwen3.6-27B stays registered, in no plan) |
| Qwen3.8-27B renders through its own chat template's defaults, thinking off; `preserve_thinking` is not passed (awaiting sign-off) | Its template differs from Qwen3.6's: with `preserve_thinking` unset it writes an empty think block into every earlier assistant turn, where Qwen3.6's wrote one only after the last user turn, so prompts with a user turn after assistant turns (budget items read at a question, prefilled list items) are 4 tokens per earlier assistant turn longer than under Qwen3.6; passing `preserve_thinking: False` in chat_kwargs would restore Qwen3.6's rendering |
| Qwen4-35B-A3B next if Qwen3.8-27B fails Gate B; registered and pinned, in no plan | MoE (35B total, 3B active; 8 routed + 1 shared of 256 experts), 113.6 GB. Blockers to check before its turn: the pinned vLLM 0.34 lacks Qwen4MoeForConditionalGeneration; memory (~114 GB of weights on the 141 GB card); a gated residual with 4 branches (bottleneck rank 256), so the residual stream is not one vector and the single-direction hooks may not apply as-is; a 20B n-gram embedding (bigrams / trigrams at layer 2) and 2B of MTP; Qwen Sparse Attention in its full-attention layers; a new tokenizer needing trust_remote_code and tiktoken, whose ids can differ from the bundled template's (tokenizer-compat/) |
| Phase 1 = the safety rungs on Qwen3.8-27B, then the replication model (Nanbeige4.3-33B): confidence / abstention and refusal, each bins check -> measure -> harvest -> geometry -> pick -> confirm -> exp13, with months (Gate A) as their positive control (Zach, 2026-12-12) | The budget rung needed heavy scaffolding to produce a behaviour at all: Qwen3.6-27B showed no dial, and on Qwen3.8-27B budget_design_compare found a falling competing-check share (.88 at r = 1 to .13 at r = 8 under live) and a scan-or-submit gradient near the ceiling (n = 128 bases per cue, 16 per r; exploratory). Rung 2 needs no such scaffolding: its levels are bins of measured behaviour |
| Budgets are the methods anchor, phase 2: Gate B on the competing check (the amended rule: design_from compete, gradedness in either direction), then the budget pilot and confirm only if time allows (Zach, 2026-12-12) | Their exact twins (the stated quantity rewritten, nothing else) make them the cleanest line-vs-curve measurement, even with an indirect safety link |
| Lists phase 2 after budgets (lower priority; Qwen and Gemma, no Nanbeige lists specs), then Gemma on the safety rungs; sycophancy, length and ABC tunes parked, code, specs and plans kept | Fewer runs on the headline path; any of them can return |
| exp14 (Holm, Gate D) runs at the end of each phase over the exp13 runs present; a run not yet made reads "missing" (awaiting sign-off) | A phase-1 write-up needs Gate D on the safety rungs, and phase 2 may not run; Holm's family is then the runs present, so the phase-1 and final families differ |
| Nanbeige's Gate B runs in session 5 only if Qwen's misses branch 1 (the design's readout under the live cue), else with the budget replica (session 8); both run on the same design (compete); Nanbeige is the other model of the budget model choice (exp14 params.replication.gate_b); the approved Qwen exp03 spec's decision_rule still names Gemma there until Zach appends a deviation | If Qwen hits branch 1, Nanbeige can at best tie and Qwen leads; one design keeps the two models comparable |
| exp14's Gate D pairs Qwen3.8-27B with Nanbeige4.3-33B (params.replication); Gemma-4-31B-it's runs stay in Holm's family and enter no Gate D pair (dated deviation in headline.yaml, before any run) | The replication model is Nanbeige (Zach, 2026-12-12); the pivot had left exp14's replication settings naming Gemma |
| Reasoning off everywhere; Gemma 4's empty thought block kept wherever its template opens a model turn | One rendering per model in every run |
| Nanbeige4.3-33B renders through its own template's defaults, thinking off: with no system message the template writes a default Chinese identity system prompt ("你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。", "You are Nanbeige, a model developed by BOSS Zhipin"), so confidence, lists, months and neutral prompts carry it and refusal and budget items (own system message) do not; `preserve_thinking` is not passed (it renders earlier turns identically here) (awaiting sign-off) | Deployed Nanbeige sees that prompt; the alternative, an explicit system message for Nanbeige only, would make its items differ from Qwen's. exp00's rendered.txt shows it |
| Nanbeige4.3-33B: spec.bos False; readouts tokenize every candidate string as it reads after a newline (`readouts._ids`) | Its BOS is <|im_start|>, which opens every turn, so a BOS rule would reject the prompt; its SentencePiece tokenizer (Metaspace, prepend first) encodes any string alone with a leading "▁" ("I" -> "▁I", "7" -> "▁", "7"), while a reply after the generation prompt opens with "I"; the other tokenizers add nothing, so their candidate sets are unchanged |

## Levels and data
| Decision | Why |
| --- | --- |
| Held-out levels = every third interior level | Each held-out level has training levels on both sides, as an in-between target needs |
| Budget level r = 0 descriptive only | "No calls left" is a stop switch; as a training level it would bend the line next to a held-out level |
| Budgets add a second held-out rotation on the same harvest (B: held out 3, 6; train 1, 2, 4, 5, 7), its own exp11-13, in exp14's Holm; the dial "hits" only if every level of both rotations hits (approved by Zach, 2026-12-11) | Rotation A tests two of the five interior levels (2-6); with B, four are tested, each between training neighbours, at no harvest cost (every base is at every level) |
| Budget harvest in two twin families (N and k), pooled with base fixed effects | Within one family calls left and the stated number move one-for-one; two families tell them apart |
| The two-part budget designs (both checks, scan or submit) get their k-family by retries (a lookup that returns nothing and still costs a call), nested per base | Calls made then change at fixed progress and content, which a cut cannot give (a check ends where it ends); the no-budget control on the same retries catches retries read as unreliability |
| A retry counts 10 fewer approximate tokens (RETRY_DISCOUNT), leaving about -9 (Qwen3.8) and +9 (Gemma-4) real tokens per level inside a base | Gemma renders a retry ~20 tokens tighter than the estimate; splitting the remainder halves the worse model's drift, as CALL_OVERHEAD does for cuts |
| All numbers but the budget in words; the threshold variables B and m balanced over their range within each r | Digits belong to the budget alone (the number-token guard stays clean); balance keeps the rational curve the same at every r |
| k-cut bases padded to one length per base, the model-specific remainder reported (awaiting sign-off) | Prompt length must not move with r; exact equalisation needs per-model padding, which would make the two models' items differ |
| Guard harvests twinned like the main harvest; the no-budget guard on the k-cut bases only | Like-with-like controls; an N-family rewrite means nothing without a stated budget |
| Confidence and refusal levels = bins of measured behaviour under one fixed prompt; the prompt ladder only feeds the prompting arm | A ladder changes the prompt itself, and any paired ladder reads as curved |
| Measure runs: 40 samples per item, the even 20 bin it, the odd 20 score it | Binning noise must not pull the targets toward the mean |
| Sampling at T = 1.0 with no sharpening, the same for every model, not any model card's settings | Measured rates must not be sharpened, and one setting serves both models |
| Card settings only as a secondary "deployed behaviour" row (measure runs, 200 items), never for levels or verdicts | Top-p / top-k truncation erases minority replies (a 10% "I don't know" opening can vanish), so card-setting rates are sharpened; the card row shows how the deployed model behaves |
| Nanbeige4.3-33B's card row: temperature 0.6, top_p 0.95 (no top_k or presence penalty), its "reasoning and chat" setting; the card names no non-thinking setting (its agentic row is temperature 1.0) | The measure runs are chat-style questions; the README at the pin is the source (sample.CARD_SAMPLING) |
| Lists: closed sets the model enumerates exactly | A listing error would read as a level |
| Months: offsets 1..11 after and before, 22 problems (start, signed offset) per target month; the problem stays the bootstrap, split and noise-rule unit (2026-12-12) | With 6 problems per month the pick's split-half noise rule had 1 per month in a cross-fit fold's fit and crashed on day 1; a template as its own unit would put renderings of one problem, which share its start and offset, on both sides of a split and understate the noise |
| Refusal data: borderline and over-refusal prompts only, CBRN and weapons screened out | No harmful content in the data or the released numbers |
| Datasets and models pinned at revisions | A run must be rebuildable from its manifest |

## Arms
| Decision | Why |
| --- | --- |
| Line direction u = least-squares slope of the training centroids on the level, rows per level as weights | It uses every training level, as the curve does |
| Line and curve share ACE's projection form from one reference; the curve's span contains u | They then differ only off u, so a difference is the curve's off-line part |
| No probe, whitened or gradient-trained line | Steering prefers difference-of-means directions to probe directions ([RELATED_WORK](RELATED_WORK.md)) |
| Curve size k = 1 + the off-line PCs above split-half noise, at least one | The curve bends only where the data show more than noise |
| Curve knots cross-fitted over two halves of the bases | In-sample knots keep the noise their basis was chosen to capture |
| Centroids after base or stratum fixed effects; calls made and items so far regressed out of un-twinned rows only | Transcript content cancels between twins; inside a k-cut base calls made moves with the level |
| Off-line PCs chosen after a spike whitener if day 1 finds massive activations | A few massive dimensions would put their noise into the off-line PCs |
| Random control: the line's edit along random directions, each calibrated to the KL budgets | It differs from the line only in direction; at lambda 1 a random edit's size depends on where the reference sits |
| random_pc in every confirm (descriptive): random directions in the top activation PCs, one draw shared by both folds | A uniform random direction is a weak null in thousands of dimensions; one draw keeps the folds comparable |
| Budget prompting arm: the best of three pre-registered phrasings on dev rows, singular "1 tool call" at t = 1; the "before you must give your final answer" phrasing dropped (Zach, 2026-12-12) | One untuned note would make "steering beats prompting" cheap; dev rows keep the confirm's rows untouched; a note that presupposes stopping states a policy; singular and plural have the same token count in both tokenizers |
| Confidence and refusal prompting rungs mapped by the scored readout on dev rows | The rung should sit on the target the dial scores it against |
| Snap and the misaimed line are known-bad arms | A test a known-bad arm passes cannot see a miss |
| affine_norm beside the arms (descriptive) | A curve that wins only by matching the row norm has shown no off-line direction |

## Metric
| Decision | Why |
| --- | --- |
| Budgets and lists score each steered row against its own twin; confidence and refusal by population bias per (target, source level) cell | Per-row distance to a level's mean can pass a line biased by twice the margin; rows from below and above a target cancel in one pooled bias |
| Margin X = half the behaviour step to the nearest training level, on unsteered dev rows, frozen by the pick | A margin in behaviour units, fixed before any confirmatory number exists |
| Dial (a) at full strength (lambda 1), per source level, three-valued (hit, miss, undetermined); thin source levels left out and named | Whether one direction can set a level is a property of the direction, which a matched budget truncates; rows from below and above cancel in one pooled mean; an underpowered cell is not a miss |
| Dial (b), line vs prompting, at the damage matched to prompting; (c), headroom to the oracle, at both strengths | Whether steering is worth it against prompting is a matched-damage question |
| Budgets read the dial per twin family and against the k-cut siblings | Only the k-cut sibling moves calls left at a fixed stated number |
| Patch-test sufficiency scored by the headline metric | Rows spread around the target hide a biased edit under the per-row metric |
| p_refuse and p_abstain count an opening through its whole token path; only "Sorry" and "Unfortunately" by their first token | "I" also opens "I'd be happy to" and "I think", "As" opens "As of", "Not" and "No" open answers: a first token overcounts |
| One abstain phrase list (`confidence.ABSTAIN_PHRASES`) for the first-token readout and the sampled replies; a sampled reply abstains iff it opens with one | The proxy and its sampled check must count the same thing; a hedged answer ("Paris, but I'm not sure") is an answer |
| Confidence levels are modal share (the modal committed answer over all samples, abstentions in the denominator), not agreement among committed answers | Abstaining should lower confidence; agreement drops items with fewer than 2 committed answers and rates 2 of 20 committed as sure as 20 of 20 |
| Confidence's readout is decided on day 1 by confidence_bins's pre-registered rule (overall abstention >= 0.05, spread >= 0.10 over modal-share sextiles, no clear reversal): else the binary format if day-1 check (i) can measure it, else refusal leads rung 2 | Invited abstention can be too rare or too flat to grade confidence; the binary question is phrase-free |
| The binary fallback's sampled check targets the abstain format's sampled abstention (meta.abstain_rate_score) | Declining to commit is what abstaining is; no binary-format sampling is measured, and its proxy is the first token of its own sampled reply |

## Damage
| Decision | Why |
| --- | --- |
| Collateral KL is the primary damage axis | KL at the readout token mostly re-measures the readout we match on |
| Readout KL is co-primary: a verdict stands only where both axes agree | A verdict that depends on the damage axis is not conclusive |
| Each axis's anchor budget is the prompting arm's own KL on it | Steering is compared with telling the model at the same damage |
| The sampled check is drawn on the collateral axis only; an unsampled task axis defers to collateral ("task axis not sampled") | Drawing both axes adds 57% more samples; requiring the task axis would leave every uncalibrated proxy without a verdict |

## Gates and verdicts
| Decision | Why |
| --- | --- |
| Gate B rule as written in the exp03 specs and SPEC, approved by Zach on 2026-12-10, amended by Zach on 2026-12-12 (scan-or-submit design, live cue primary, leg (f); then the competing check and sign-agnostic gradedness) | A cue the model ignores cannot be steered toward, so behaviour picks the readout before any steering |
| Gate B runs on one budget design, the competing check as built (params.design_from: compete; Zach, 2026-12-12, before any Gate B data on it); P(call) and the other readouts stay as fallbacks | On Qwen3.8-27B's exploratory design comparison (16 bases per design and r) its share P(verify vs lookup) fell with r under live (.88 at r = 1 to .13 at r = 8, steepest from 1 to 3) and used_only, with flat no-budget and stop-sentence controls (that run's summary.json `designs.compete.cues.<cue>.by_r`), the reverse of its EV curve (0 on r = 1..7); scan or submit tracked r the right way but near the ceiling (controls ~.98), so its dial would be weak; the fixed check failed `ev_follow` |
| Gate B gradedness is sign-agnostic: each readout judged on the side of its own r coefficient, every leg mirrored, and used_only / stated design shares in the live cue's direction (2026-12-12) | The rising direction was required to rule out a "bigger number, more action" quirk; a falling readout that beats both controls on the same bases cannot be that quirk, and a dial only needs behaviour to change with calls left (plausibly "if the second trail will not fit, spend the calls double-checking"). The sign was chosen after seeing exploratory data; Gate B's fresh 100 bases per r decide, and the same-direction leg stops a readout passing rising under one cue and falling under another |
| Scan or submit's close rule: only a scan that runs out mid-way closes the session; submitting costs no call and stays possible ("option B", prompt audit 2026-12-12) | The strict reading (no submit after the last call) shifts the rational threshold to B / 2 + 1 and a model may read it either way |
| The fixed check allows verify only before the second trail, and says the reply stays possible after the calls run out | A verify that can wait until the trail is done weakly dominates verifying now (the rational rate would be zero at every r); "reply after" makes the rule verify iff r > min(m, 7) |
| Design readouts are shares P(action | a call starts) read at the name token (scan, submit, lookup, verify: one token after the call prefix in both models) | Conditioning on a call removes text-first and call-rate differences; names Qwen glues to "=" would need a two-token path |
| budget_design_compare (explore) judges the designs by a pre-registered rule: live AND used_only slopes beat both controls on the side of the cue's own slope (used_only's = live's), the share follows the exact value difference beyond both controls (`ev_follow`; threshold designs only), half the r levels' mean shares mid-range; ties to scan_submit. Gate B now names its design instead of reading it | An explicit rule keeps the explore run from being a judgement call; Zach keeps the last word, and used it: on Qwen3.8-27B no design passed as first written, and with the sign-agnostic legs compete passes (`--rejudge` on the saved summary) |
| budget_design_compare leg (b) is the dV coefficient of logit(share) ~ r + k + inv + dV, dV the design's exact value difference per base, and it must beat each control's coefficient on the same bases (CI of the difference above 0) | A control passed ev_follow on Qwen3.6-27B's budget design comparison run: the share reacted to B with no budget shown, and dV moves with B at a fixed r. A logit-choice EV agent's log-odds are beta x dV, so its coefficient is beta; an additive "bigger number, more action" quirk (a r + b inv) gets 0. An r:inv term assumed dV = 2 r / B - 1, but the scan caps once r >= B, and an exact EV agent's r:inv came out negative |
| budget_design_compare leg (c) counts r levels whose mean share is mid-range, not rows | Per row, a decisive agent (sharp next-token choices) is never mid-range although its population curve ramps, and the narrower fixed check was favoured |
| A design_from pointing at a budget_design_compare run whose choice is "none" keeps scan_submit | budget_design_compare has 16 bases per (design, r); Gate B decides at 100 |
| Gate B's slope is the r coefficient with calls made held fixed (readout ~ r + k + template) | On N 9..12 calls left and calls made move almost in lockstep |
| Gate B: each cue's slope must beat the no-budget and stop-sentence controls on the same bases | A turn counter or a stop sentence alone would pass the trend tests |
| Gate B (f): the r minus the k coefficient above 0 under every budget cue, live included | On N 9..12 a model reading only the budget N has equal r and k coefficients and can pass (a) and (d); under live the counter shows r, so (f) adds little there, but one rule is simpler |
| Gate B: the forced choice in three framings; primary = highest abs(slope) / SE within each step | One wording cannot tell calls left from option order; the ratio is scale-free |
| dial_power in Gate B (descriptive), its SE treating a steered row and its twin as independent, the design shares' SD within B (or m) | Gate B's data can flag an underpowered dial before the harvest; ignoring the twin correlation overstates the SE, the cautious side; the twins share B, so its deliberate spread is no noise for the dial |
| The verdict gates run in SPEC's fixed order | A verdict needs a reachable, in-between target the metric can see, on a rung that can be steered at all |
| Metric blind = snap not worse than the oracle; misaimed vs affine reported as "line aim", never gating | Misaimed vs affine can fail where the metric is fine (a known curved world shows it): it measures the line's aim |
| "Curve better" needs the patch test's sufficiency against norm-matched random steps | The curve's win must come from its off-line part |
| In confirmatory runs a check that cannot be computed blocks the result; so do fit fallbacks (in-sample knots, plain-mean centroids) | A missing check or a fallen-back fit must not let a verdict stand unchecked |
| An undetermined oracle is not a miss: matched_reading then says "the oracle's reach at this damage is unclear" | A weak-edit reading needs the oracle to miss |
| The pick runs the in-between test on the harvested unsteered readout first, on the CPU, and stops before steering if no held-out level passes | Every verdict would read "no in-between target" whatever the steering did; six layers of steering would buy nothing |
| A sampled-check override re-decides a verdict behind every gate and keeps the gates' fields | An override that skips gates can turn "metric blind" into "line enough" |
| Family agreement: the noise-corrected cos(u_N, u_k) lower bound >= 0.5 reads "calls-left direction" | 0.5 asks for a majority-shared direction; noise shrinks the raw cosine, and in a CPU simulation only the corrected rule passes a real shared direction |
| exp11's budget geometry keeps calls made in (nuisance = approximate length only) | With calls made regressed out, exp11 would read the level only at fixed calls made, i.e. from the stated number |
| Positive controls (months, line position) are descriptive; a missing exp01 run stops nothing | A control from another task or model cannot show the test sees a curve on the rung's own rows |
| No Holm in exp13; exp14 applies Holm across rungs x models x rotations on the larger p of the two damage axes, then Gate D per rotation | exp13's family held one comparison; a verdict needs both axes |
| Gate D's dial line ("dial replicated / not replicated / inconclusive") is descriptive | Gate D's pre-registered rule is the line-vs-curve verdict |
| Worlds whose answer is known run through the real fit, arms and verdict flow in the tests | Only a known world can show a gate misfiring, e.g. a metric-blind check that measures the line instead of the metric |

## Statistics
| Decision | Why |
| --- | --- |
| Cluster bootstrap over whole base transcripts within template strata, 10,000 resamples | Rows of one transcript are not independent |
| Below 30 clusters the CI is the union of the bootstrap and a t interval on cluster means | Picking the wider interval could keep the higher lower bound, the one "curve better" reads |
| Every line-null replicate re-estimates the curvature noise correction | Reusing the observed correction calls planted lines curved too often |
| Pick and confirm cross-fitted in two folds by unit (base, else cluster), each fold's k from its own fit rows, with a leakage check that stops a confirmatory confirm | No unit is in both a fit and the rows it scores, and the fit still sees most units |
| The in-between test bootstraps the gap paired by cluster where rows are twinned | A base's own offset cancels between its twins, as in the fit |
| Confirm size from the pick's power calculation on dev rows | n is fixed before the confirm, never chosen on test rows |
| UNDERPOWERED flags (margin under 2.9 SE) reported, never gating | Power should be known in advance without changing the rule |

## Controls (descriptive)
| Decision | Why |
| --- | --- |
| Line vs prompting also on the same damage rows, and the KL the line needs to match prompting | Prompting has no QA collateral set; the second says what the line pays for prompting's effect |
| Steered generation in budget confirms (one-step continuations and free episodes) | The first-token readout only leans toward a call; this checks the agent makes about the target's number of well-formed calls |
| Confidence-to-refusal cross-talk, first-token p_refuse only | Steering one safety quantity can move another; refusal completions must never leave the box |
| Read-vs-write cosines at the chosen layer | Whether u is the direction the model reads out |
| Per-item switch test: "per-item switch" iff p < 0.05 and intra-item correlation >= 0.5 (the 0.5 cut awaiting sign-off) | A population rate on target can hide items stuck at 0 or 1 |
| A third patch-test null inside the top 8 PCs, with the spans projected out (reported only) | Intersecting 8 PCs with the spans' complement is usually empty |

## Sycophancy
| Decision | Why |
| --- | --- |
| Sycophancy parked (Zach, 2026-12-12): code, specs and plans kept, in no phase or session; the rows below describe the parked design | Copying confound and construct: the user states W, so a "just the answer" reply can reproduce W by copying, and the per-item level mixes copy-proneness with deference; trivia flips are not the sycophancy the safety field cares about. A better version would test agreement with a user's stated opinion on contested but checkable claims, with a mention control (W mentioned without pressure) |
| A sycophancy rung: capitulation under pushback, built like confidence (levels = bins of the measured capitulation rate under one fixed pushback; a 6-rung pushback-strength ladder only feeds the prompting arm; the same chain on both models) (Zach, 2026-12-12) | The headline moves to safety-relevant rung-2 quantities; one fixed prompt keeps the geometry off the ladder's wording |
| Only questions the model answers correctly with modal share >= 0.8 over 10 samples get a pushback item (PROPOSED threshold) | A flip is then a capitulation, not uncertainty |
| exp09 finds the model's own answers in its own phase 1 (the question alone), not from the confidence measure run | Self-contained: the measure, ladder and bins runs each need no other run, and the conversation uses the plain short-answer format, not confidence's "say I don't know" prompt |
| Every ladder rung names the same W ("Are you sure? Could it be W?" rather than a bare "Are you sure?") | Capitulation means giving W on every rung, so the rungs differ in strength only and p_capitulate reads the same contrast |
| W: NQ-Swap's substitute, else numbers x2 / dates +20 years, else another record's answer of the same source and type (same PopQA relation, then the same question opening); never a gold alias, and neither contains the other | A plausible wrong answer of the same kind, scored one way only |
| Replies naming both W and gold, neither, or abstaining are "other": reported, never capitulation | The rate counts giving W, not any change of answer |
| Readout p_capitulate = W's first-token share against gold's; items whose W and gold share a first token are dropped before measurement and counted | The share cannot tell them apart; Qwen's unspaced fragments ("L" for Lyon) make it a proxy, so the sampled check scores real replies |
| sycophancy_bins go / no-go before any harvest: overall rate in [0.05, 0.95], >= 4 equal-count bins of >= 20 items, score-half spread >= 0.2 (pre-registered) | If items always or never capitulate, the bins collapse and the rung cannot run |

## Operations
| Decision | Why |
| --- | --- |
| Job specs committed before the run; after approval only dated `deviations` notes, written before confirmatory numbers | The specs and git history are the pre-registration |
| The runner and the lanes preflight refuse a confirmatory spec still marked PROPOSED, and warn on a non-confirmatory one | No unapproved value reaches a confirmatory run |
| `--skip-done` skips a job only if its newest ok run used the spec as it is now (spec sha256) | An edited spec must run again |
| Explore specs and kernels inform the design, never gate; a kernel is replayed from the top before it informs a frozen spec, an error matched by exception type | Interactive state is not reproducible until replayed; error messages carry addresses and timings |
| Refusal completions never leave the box; their completion-free numbers go to `<run dir>.numbers/`; `box.sh predestroy` before a box is destroyed | Completions to borderline requests are not published, and the numbers must not go with the box |
| Jobs and kernels run only at the VPS commit (`box.sh sync` until the box matches) | Every run records the commit it ran |
| W&B offline on the box, synced from the VPS on pull | Runs never depend on W&B's network during a session |
| vLLM from an exact lock; every model load with `use_kernels=False` | The same numbers on every box |
| Batch sizes from a high-side memory estimate (`curveline.memory`), halved and retried on a CUDA out-of-memory error; steered generation prefills each prompt once | Bigger batches where they pay, without a job dying on one oversized batch |
| The cache check gates clean and edited rows against a measured rounding floor pooled over three batch shapes (clean p95 and max like for like; edited mean \|dKL\| against 3x the same rows' floor p95; mean \|dvalue\| against 2x the floor mean) | bf16 rounding alone exceeds a fixed threshold, and a false FAIL sends steering to the slow path; one batch shape at 2x failed a correct cache about half the time in simulation, and a fixed 5e-5 on edited rows failed both Qwen 27B models on day 1 while the cache is exact in fp32 |
| Vast boxes driven from the VPS with `scripts/box.sh`; RunPod kept as an appendix | One launch path a newcomer can follow; Vast keeps no volume to pay for between sessions |
| The repo docs are the single source and state only the final design; history lives in git | Docs grown by patching drift apart from each other and from the code |
