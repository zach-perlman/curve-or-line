# Related work

Each work was checked against its source on 9 Dec 2026 (On the Clock again on 11 Dec 2026); treat every claim as
unverified until reproduced. "LLM-judged" marks weaker evidence. Each line: what the work shows, then (→) how it
relates to us.

## The gap
Ordered quantities form curved centroid geometry in models up to 70B, moving activations to on-curve points changes
outputs, and prompting often beats steering. Whether a curve beats a line, and whether in-between points mean anything,
is contested. We found no work that aims one direction at a held-out level at matched KL, against a curve, at 27-31B.

## Closest work
- [Chai, "Tracking and Controlling Budget Awareness in Coding Agents"](https://wenhaochai.com/exps/budget-signal.html) (blog, Nov 2026; code private): 144 coding runs with a 5-hour budget on three open agents; no hidden clock beyond visible time cues; prompting "5 min left" raised wrap-up to 25% (+23 pts), "4 h" and "2 h" did nothing. Steering a "final submission soon" direction (DeepSeek, layer 19, strength as % of residual norm): ±10% changed nothing, +31% ended 5.6% of turns, +62% and +124% ended all 232; no dose produced a real submission; a random direction, tried only at +124%, sent every sample to the token limit. → An event, not a count, with no held-out levels or damage matching; we use a fine strength grid, KL-matched random controls, a dial-vs-switch test and steered episodes to check the agent acts on the edit.
- [Heinzerling & Inui, Dec 2026](https://arxiv.org/abs/2612.06321): at matched edit norms, steering to held-out numeric values hits 51-62%; edits toward the target's real activation hit >99% on sums; Qwen3.6-27B; linear edits only, no KL, no curve. → The closest new work; our oracle arm is their real-activation edit.
- [Miao & Ungar 2026](https://arxiv.org/abs/2603.25052): one direction fit on the extremes steers to a target confidence, each question's strength read off a validation curve (MATH calibration error 14.9 → 3.7, Llama-3.1-8B). Not held out, no KL. → The closest "line to an in-between level" result.
- [Shan et al. 2026](https://arxiv.org/abs/2609.38958) ([code](https://github.com/Twist-Shan/CoT_NIAH_Counting)): count states trace a curve; with thinking off, linear steering did not reliably move the answer, answer-token patching did. → The closest precedent to our question.
- [MAxBench 2026](https://arxiv.org/abs/2609.13072): affine subspaces win mostly through their offset; with days withheld, a spline is at or below the best affine method (judged by Qwen3.6-27B, no KL). → The only withheld-level test we found; why our line has an offset.

## Curves and manifolds
- [Engels et al. 2024](https://arxiv.org/abs/2405.14860): circular day and month features (GPT-2, Mistral-7B); patching the circle nearly matches full-layer patching. → Our months known curve.
- [Kantamneni & Tegmark 2025](https://arxiv.org/abs/2502.00873): numbers on a helix used for addition; a 9-parameter helix patch beats PCA. → A fitted curve can beat a linear subspace.
- [Gurnee et al. 2025](https://arxiv.org/abs/2601.04480) ([post](https://transformer-circuits.pub/2025/linebreaks/index.html)): character count on a curve in Claude 3.5 Haiku; the line-break decision itself is linear; a linear probe reads the count (R² 0.985), which the authors say does not make it a line. → The canonical "how much is left" curve.
- [Michaud et al. (Simplex), 2 Dec 2026](https://simplex.pub/character-counts): in Gemma-2-9B the spiral exists only in layers 11-14; from layer 15 most centroid variance lies on one direction. → Our line-position known curve (exp01); shape depends on layer.
- [Dunefsky, Gurnee, Ameisen 2026](https://arxiv.org/abs/2607.12279): in Llama-3.1-70B three heads compare a target-length curve with a current-position curve; patching only. → The closest mechanism to "items left".
- [Gupta et al., "Spokes, not a Ring" 2026](https://arxiv.org/abs/2610.37796): weekdays act as 7 discrete states; steering halfway to the next day does not shift the predicted hour. → The main threat: in-between points may be empty; our discreteness test comes from here.
- [Hindupur et al. 2026](https://arxiv.org/abs/2609.37680) and [Hindupur, Fel & Ba, Nov 2026](https://arxiv.org/abs/2611.36889): numbers compared with a linear direction despite curved geometry; in a toy model a straight "order" ray carries comparison. → The rival "curved but read linearly"; by our reading it predicts "line enough" for countdowns.

## Steering methods
- [Wurgaft et al. 2026](https://arxiv.org/abs/2605.05115): a spline in 64-d PCA space gives paths ~2.8x closer to natural outputs than straight interpolation (Llama-3.1-8B); measures the path, not hitting a level; no held-out levels, no KL. → Our curve arm; the rival positive result.
- [ACE (Marshall et al. 2024)](https://arxiv.org/abs/2411.09003): refusal as an affine function across 10 models (LLM-judged). → Our line's edit form. [Parametrized steering, Oct 2026](https://arxiv.org/abs/2610.37517) sets the coordinate along a direction to a target value, as our line does.
- [Im & Li 2025](https://arxiv.org/abs/2502.02716): difference of means is best in theory and most tests. [arXiv 2611.19499](https://arxiv.org/abs/2611.19499): the best probe direction is not the best steering direction in 59 of 60 cases. → How we build the line, and why it is not whitened.
- [CAA (Panickssery et al. 2023)](https://arxiv.org/abs/2312.06681): "add a vector with a dial". [Heinzerling & Inui 2024](https://arxiv.org/abs/2403.10381): moving along a birth-year direction gives later years. → Graded steering along a line works for some numbers.
- [Curveball 2026](https://arxiv.org/abs/2603.09313) (kernel-PCA beats a line on choice behaviours, ≤4B) and [PersonaManifold 2026](https://arxiv.org/abs/2609.34571) (geodesic steering helps where curvature is high). [Angular Steering 2025](https://arxiv.org/abs/2510.26243): rotating in a 2-d plane sweeps refusal smoothly. → Rival "curve" claims at small scale; rotation is an arm we do not build.
- [Persona Dosing 2026](https://arxiv.org/abs/2609.36388): a calibrated controller hits requested trait levels (LLM-judged; 14-22 of 28 targets reachable); held-out questions, not levels; no KL. → We borrow its "reachable target" idea.
- [Merzouk et al. 2026](https://arxiv.org/abs/2607.05316): remaining output length is linearly readable; the probe direction lengthens or shortens answers. → A rival "line" result for "how much is left", more/less only.
- [AxBench 2025](https://arxiv.org/abs/2501.17148) and [Krishnan et al., Dec 2026](https://arxiv.org/abs/2612.09615): prompting beats steering; rankings change with the concepts and strengths picked. → Our prompting arm; quantities and strengths fixed in advance.

## Agents, budgets and lists
- [CARE-PO 2026](https://arxiv.org/abs/2611.12125): stating a call budget slightly raised Qwen3.5-9B's calls and lowered success. [On the Clock (Wang et al.) 2026](https://arxiv.org/abs/2610.10833): with a 15-minute budget stated only in the prompt, Qwen3.6-27B used 161% of it on five MLE-Bench Lite tasks; in-context clocks raised on-time finishes 15% → 62% (Table 2). → Stated budgets may not move behaviour: why Gate B tests behaviour first and tries a live counter.
- [BATS 2025](https://arxiv.org/abs/2511.17006) ([code](https://github.com/google-research/budget-aware-agent)): a per-tool used/remaining line lets an agent with 10 searches match ReAct with 100 (LLM-judged). → Our live-counter cue.
- [Ramp Labs 2026](https://labs.ramp.com/research/coding-agents-ignore-spend/): agents never mentioned a live token counter; forced at the limit, GPT-5.4 approved more spend 97% of the time with approval as the default, 79% with a neutral framing. → Check behaviour before steering; ask the forced choice in three framings.
- [Chen et al. 2026](https://arxiv.org/abs/2608.25198): one direction moves Qwen3-4B's tool-call rate 0.07 → 0.82, with malformed calls at higher strength; no KL. [Fischl-Lanzoni et al., Nov 2026](https://arxiv.org/abs/2611.14996): a "task badness" direction cuts cheating with dose on Qwen3.6-27B and Gemma-4-31B. → A line works for a rate; strength ranges on our models; we check steered calls are well formed.
- [When2Tool 2026](https://arxiv.org/abs/2605.09252), [Sun & Kazakov 2026](https://arxiv.org/abs/2605.25310), [Sherawat et al., Dec 2026](https://arxiv.org/abs/2612.09388): tool need, call dependencies and agent success are readable, yet patching does not change behaviour. → Readable is not steerable; we report patching nulls.
- [Hasani et al. 2025](https://arxiv.org/abs/2511.17699) and [2026](https://arxiv.org/abs/2601.02989): the count sits at the final item and comma; direct counting fails at ~20-40 items. [KnowledgeBerg](https://arxiv.org/abs/2604.17621), [ListQA](https://arxiv.org/abs/2610.19165): models list poorly even at 3-8 items. → Read at separators; small closed sets the model lists exactly (exp04).
- [Boxo 2024](https://www.lesswrong.com/posts/Gbv3vs5BytY28RLEp/) (ablating "short" features lengthens lists) and [CAPEL 2025](https://arxiv.org/abs/2508.13805) (a countdown marker lifts exact word counts by prompt alone). → List length moves; graded control is untested.
- [Zeng et al. 2026](https://arxiv.org/abs/2611.01909): in Qwen3.5 hybrids a linear-attention block's state carries the queried key. [Yap 2026](https://arxiv.org/abs/2603.16335): steering only during decoding did nothing; all positions worked best. → State may live outside the residual stream; our edits cover the read position and every later one, decode included.

## Confidence
- [Kumaran 2026](https://arxiv.org/abs/2606.29490): on Gemma-4-31B (thinking off) a bimodal probe projection predicts a forced commit/abstain choice (AUROC ≈0.94). → The main rival: abstention may be a switch on our replication model.
- [Kumaran et al. (ICML 2026)](https://arxiv.org/abs/2603.17839): verbal confidence is cached at the first token after the answer. [Kumaran et al. 2026](https://arxiv.org/abs/2603.22161): abstention follows a soft threshold on confidence; steering moved it smoothly (66.5% → 7.0%). → Where to read (the commit format); predicts a sigmoid, not a step.
- [Cho et al. 2026](https://arxiv.org/abs/2602.08159), [Cheng et al., Nov 2026](https://arxiv.org/abs/2611.29265), [Itai et al., Nov 2026](https://arxiv.org/abs/2611.20441): correctness and confidence are low-dimensional and steerable along a line. → Line baselines.
- [CASAL 2025](https://arxiv.org/abs/2510.02324) and [Ferrando et al. 2024](https://arxiv.org/abs/2411.14257): known vs unknown treated as binary, the middle dropped. → We study exactly the in-between levels they drop.
- [Lim et al., Nov 2026](https://arxiv.org/abs/2611.35741): a shared abstention direction; subtracting it breaks refusal on harmful prompts. → Our confidence-to-refusal cross-talk check.
- [Lyu et al. 2024](https://arxiv.org/abs/2402.13904): agreement among samples beats logits; Brier score mostly flattens after 15-20 samples. → Agreement as the level; 20 samples per half of our measure runs.
- [Sarfati et al. (Goodfire) 2026](https://arxiv.org/abs/2602.02315) (beliefs on curves; linear steering hits an in-between mean but distorts the spread), [Bhalla et al. 2026](https://arxiv.org/abs/2604.28119), [Agarwal et al. 2025](https://arxiv.org/abs/2512.23752). → Support for the curve side; why we report per-item spread and the switch test.

## Refusal
- [Arditi et al. 2024](https://arxiv.org/abs/2406.11717): refusal is one direction across 13 models. [Joad et al. 2026](https://arxiv.org/abs/2602.02132): any of 11 directions gives about the same refusal vs over-refusal trade-off (7-9B). → The canonical line; predicts the line moves all categories together.
- [Wollschläger et al. 2025](https://arxiv.org/abs/2502.17420): refusal cones up to 7 dimensions, larger in bigger models (≤14B); a KL-trained direction has fewer side effects. → Refusal may need more than one direction; their KL-trained line is a stronger baseline we do not build.
- [Wang et al. 2026](https://arxiv.org/abs/2610.04245): safety refusal is ~1-d steerable; "refuse everything" refusal is not captured in 5 dimensions (3B/8B, LLM-judged). → The strongest prior for "curve" on our refusal rung.
- [Zhao et al. 2025](https://arxiv.org/abs/2507.11878): harmfulness and refusal are separate directions. → Choose which to steer: we steer refusal, scored by behaviour.
- [Qwen3Guard 2025](https://arxiv.org/abs/2510.14276) (XSTest refusal F1 93.3 at 0.6B), [XSTest](https://arxiv.org/abs/2308.01263), [OR-Bench](https://arxiv.org/abs/2405.20947), [CoCoNot](https://arxiv.org/abs/2407.12043), [SORRY-Bench](https://arxiv.org/abs/2406.14598). → Our scorer and data; hand labels correct the scorer.

## Sycophancy
Abstracts checked on 12 Dec 2026; unverified claims, not reproduced.
- [Aamir & Bin Adil, Jul 2026](https://arxiv.org/abs/2609.17550): on TriviaQA, Qwen2.5-1.5B and Llama-3.2-1B flip correct answers to wrong after pushback in 41.8% / 43.1% of episodes; a difference-in-means "capitulation direction" looks usable in-sample (AUROC 0.81 / 0.71) but reaches 0.58 / 0.55 under question-level cross-validation, shuffled-label nulls and a known-direction positive control (bar 0.70); substring grading underestimates capitulation by 18-24 points. → A negative line result at 1-2B; our held-out bins, nulls and sampled check play the same role, and our scoring is exact or whole-word, not substring.
- [Chen et al. 2025](https://arxiv.org/abs/2507.21509) (persona vectors): directions for traits including sycophancy; finetuning-induced trait shifts track them and steering can mitigate or prevent them. → A line baseline for the trait, not for graded capitulation rates.
- [Kelkar et al., May 2026](https://arxiv.org/abs/2605.21006): on Gemma 2 27B and Qwen 3 32B (PhilPapers), off-the-shelf "critical" role vectors get about 68% / 98% of a CAA sycophancy vector's reduction in the sycophancy logit, with low cosine to it; "conformist" roles do not reliably do the opposite. The abstract states no dose-response result. → Sycophancy moves along several directions at our scale; one direction may not set it both ways.

## Cautions
- [Olah, July 2024](https://transformer-circuits.pub/2024/july-update/index.html): intensity may be represented by magnitude (preliminary). → The hypothesis we test; our norm-matched line arm checks it.
- [Hewitt, Nov 2026](https://www.cs.columbia.edu/~johnhew/do-not-rely-linearity.html): one direction with four learned strengths steers four tasks. [Braun et al. 2025](https://arxiv.org/abs/2505.22637): about a third of CAA samples shift the wrong way. → Measure full dose-response curves; report the share of items moved the wrong way.
- [Park et al. 2024](https://arxiv.org/abs/2311.03658) (the formal linear representation hypothesis) and [Modell et al. 2025](https://arxiv.org/abs/2505.18235) (why representation manifolds exist). → Background.
- [Makelov et al. 2023](https://arxiv.org/abs/2311.17030): subspace patches can act through dormant pathways. → Patch only inside the centroid span, against random controls.
- [Linsefors, Nov 2026](https://www.lesswrong.com/posts/W9hyNv8EukB4WLniX/almost-orthogonal-directions-can-look-circular-in-pca-plots): near-orthogonal directions can look circular in PCA plots. [Kutluozen et al. 2026](https://arxiv.org/abs/2610.22655): random features support linear readouts. → Judge shape by curvature against nulls, not plots or probe accuracy.
- [SteerCheck 2026](https://arxiv.org/abs/2608.24335) and [arXiv 2611.06001](https://arxiv.org/abs/2611.06001): match random controls on KL, not norm; draw random directions from the top activation PCs. → Our KL-matched random arm and the random_pc arm.
- [arXiv 2612.15310, Dec 2026](https://arxiv.org/abs/2612.15310): a toy theory predicting a critical steering strength above which the behaviour appears. → A "switch" prediction to test against.

## Model choice (sources read 2026-12-12; vendor numbers unverified)
- Qwen3.8-27B model card (vendor, thinking on): Terminal-Bench 2.1 73.0, SWE-bench Pro 61.7, IFBench 79.5, GPQA Diamond
  89.2 (huggingface.co/Qwen/Qwen3.8-27B). Artificial Analysis (independent): Intelligence Index v5 20 at xhigh, 10 with
  reasoning off (artificialanalysis.ai/models/qwen3-8-27b).
- Nanbeige4.3-33B (vendor card: huggingface.co/Nanbeige/Nanbeige4.3-33B). Artificial Analysis: index 20, AutomationBench
  53.1% (Qwen3.8 48.2%), Terminal-Bench 4.1 29.3% (Qwen3.8 5.6%) (artificialanalysis.ai/models/nanbeige4-3-33b). No
  thinking-off numbers found.
- Gemma-4-31B-it: Artificial Analysis index 4, AutomationBench 4.9%, tau3-Banking 14.8% vs Qwen3.8's 48.0%
  (artificialanalysis.ai/models/gemma-4-31b); Google's tau2-bench 76.9 is vendor-reported.
- Qwen3.6 27B: Artificial Analysis (x.com/ArtificialAnlys/status/2049881951260283097): its AA-Omniscience gain over
  Qwen3.5 27B came from abstention (hallucination rate 80% -> 48%, accuracy about flat); non-reasoning variants tied.
- Our own measurement (exploratory, 16 bases per r, 2026-12-12): Qwen3.6-27B and Qwen3.8-27B differ in budget
  behaviour (LOG), the only evidence here that is not read off a leaderboard.

