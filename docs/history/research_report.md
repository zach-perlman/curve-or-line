> **History, frozen on 11 Dec 2026:** the research report the design started from (3-4 Dec, patched by date), kept as written; its line-up and costs are superseded.
> The current state lives in [SPEC.md](../SPEC.md) and [PIPELINE.md](../PIPELINE.md); costs in [RUNBOOK.md](../RUNBOOK.md) "Time and cost".

# Pit lines against curves on one H200

Study **Qwen3.6-27B with thinking off as the primary model** and **Gemma-4-31B (instruct plus base) as the replication**. Iterate on **Qwen3.5-9B and 9B-Base**, and calibrate the pipeline first on two already-studied models where curves have been published: **Llama-3.1-8B (base and Instruct) and Gemma-2-9B base**. Rerun only the headline figure on Qwen3.8-27B, and keep MoE models, gpt-oss, Nemotron and Gemma-4-12B out of the core claims. Gemma-4-31B earns its place because it is dense and uses only softmax attention. That makes it the only model in the line-up that can tell "curved because Qwen's linear-attention recurrence bends things" apart from "curved in the representation itself", and Simplex's character-count study already includes it. Rent **one H200** (the Vast.ai figure of about $3.69/h from 3 Dec is superseded; see Prices). Gemma-4-31B's 59 GB of weights ran out of memory at about 2k tokens on an 80 GB card in your last project, and the budget transcripts are longer than that. A plan of about 90 GPU-hours costs about $350 at Vast's one-GPU listing of 4 Dec ($3.89/h) and still fits under $500 at RunPod's $5.29 Secure rate. Start every rung with a cheap behavioural gate, because the literature predicts some cues will fail outright. A budget stated once barely changed Qwen3.5-9B's tool use (8.50 vs 8.26 calls), so your stated-once condition will probably become a "represented but ignored" study rather than a steering target. The central comparison has no published precedent: no paper pits a calibrated single direction against a curve at held-out levels under matched KL damage. The six arms, the KL frontier and a paired, template-clustered equivalence test (TOST) against a pre-registered smallest effect therefore belong in the job spec before any run. Your verification plan already targets the failures documented for agent-run interpretability. It needs five small additions: a pilot history, a deviations log, a plan-vs-code diff at each gate, hashed raw outputs, and a lock that stops the agent editing specs, recompute scripts or VERIFIED.md cards.

## Qwen3.6-27B leads; Gemma-4-31B separates architecture from representation

**Primary model.** Qwen3.6-27B (released **21 April 2026**) is a hybrid. In every group of four layers, three Gated DeltaNet linear-attention layers are followed by one gated-attention layer, over 64 layers of width 5120 ([Qwen3.6-27B card](https://huggingface.co/Qwen/Qwen3.6-27B); [Qwen HF listing](https://huggingface.co/api/models?author=Qwen&sort=createdAt&direction=-1&limit=40)).

It has the deepest stack of interpretability tools of any candidate:
- a Jacobian lens on the Neuronpedia hub, fitted on 1,000 prompts ([neuronpedia/jacobian-lens](https://huggingface.co/neuronpedia/jacobian-lens));
- a community collection with an NLA, an "olens" oracle-lens model, skip and modulation lenses and a BSF checkpoint ([ceselder collection](https://huggingface.co/collections/ceselder/qwen-36-27b-good-meta-models));
- separate oracle-lens pilots ([HF oracle search](https://huggingface.co/api/models?search=oracle&limit=100&sort=createdAt)).

Its 55.6 GB of bf16 weights (27.78B parameters, per the Hugging Face API) fit on one 80 GB card, and your bridge-jspace hooks already run it ([bridge-jspace style digest](/home/claude/style_digest/style_digest.md)). Its tokenizer splits digits one at a time, so every countdown value from 0 to 9 is a single token.

It has two real costs. **There is no Qwen3.6 base checkpoint and no small Qwen3.6 size.** Qwen3.5-family models also lack Qwen3's `/think` soft switch, so thinking must be turned off through `enable_thinking=False`, set the same way in vLLM and in hooked runs ([Qwen3.5-2B card](https://huggingface.co/Qwen/Qwen3.5-2B)).

**Replication model.** Gemma-4-31B's job is scientific, not just confirmatory. It is dense, with 60 layers of width 5376 and only softmax attention: five sliding-window layers (1,024 tokens) for each global layer ([Gemma-4-31B config](https://huggingface.co/google/gemma-4-31B/blob/main/config.json)). If a quantity is curved in Qwen but straight in Gemma, the curve could come from Qwen's recurrent state rather than from the representation. If it is curved in both, that explanation is ruled out.

Its resources:
- Base and instruct checkpoints exist for every Gemma 4 size ([HF Gemma 4 listing](https://huggingface.co/api/models?author=google&search=gemma-4&sort=createdAt&direction=-1&limit=40)).
- It has a Jacobian lens, a Neuronpedia page, and a Matryoshka SAE at layer 30 only ([decoderesearch/gemma-4-saes](https://huggingface.co/decoderesearch/gemma-4-saes)).
- Simplex found it represents character-count periods 8, 4 and 2 at layer 32 ([Simplex](https://simplex.pub/character-counts/)).
- A 2026 study found that its commit-or-abstain decision is a near-binary axis, which makes it the natural reference model for the confidence rung ([2606.29490](https://arxiv.org/html/2606.29490)).

Three traps come with it:
1. Its tokenizer does not add `<bos>` to raw strings. That made nnsight traces silently return garbage until a fix landed on main after the latest release ([nnsight #782](https://github.com/ndif-team/nnsight/issues/782)).
2. With thinking off it still emits an empty thought block, which must be rendered the same way in every run ([Gemma-4-12B card](https://huggingface.co/google/gemma-4-12B)).
3. Every decoder layer multiplies its whole hidden state by a learned `layer_scalar`, which changes how steering norms must be matched (see the steering-comparison section below).

**Fast iteration.** Use the Qwen3.5 ladder. It is the only newer family with a base checkpoint at every small size (0.8B, 2B, 4B, 9B), and every size uses the same 3:1 hybrid layout as the 27B ([Qwen3.5-9B config](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json)). Qwen3.5-9B-Base has Qwen-Scope TopK SAEs on all 32 layers ([Qwen-Scope 9B-Base card](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_100)) and a Jacobian lens. The 9B instruct model has no lens ([neuronpedia/jacobian-lens](https://huggingface.co/neuronpedia/jacobian-lens)). Use 9B and 9B-Base as the development split for every rung and as the primary models for ABC, and use Qwen3.5-0.8B for unit tests. Do not assume layer choices transfer by depth fraction alone: across six Qwen3.5 sizes, the query-building computation spreads over a chain of blocks at larger scales ([Zeng et al.](https://arxiv.org/abs/2611.01909)).

**Newest checkpoint.** Qwen3.8-27B (5 August 2026) is the newest open Qwen that fits on one GPU, and it shares the 27B architecture. Rerun only the headline figure on it by changing the model ID. Its thinking and `preserve_thinking` both default to on, so set both off explicitly. Otherwise multi-turn tool transcripts will carry hidden reasoning ([Qwen3.8-27B card](https://huggingface.co/Qwen/Qwen3.8-27B)).

**Positive controls.** The two 2024 models are positive controls, not study subjects. Llama-3.1-8B is the centre of published curve-versus-line steering work:
- Wurgaft et al. compared manifold and linear steering at its layer 28 ([Wurgaft et al.](https://arxiv.org/html/2605.05115v1)).
- Gupta et al. found that on-manifold weekday steering in the base model is step-like at layer 2, with seven sensitivity minima at the weekdays, and smoother at layer 28 ([Spokes, not a Ring](https://arxiv.org/html/2610.37796v1)).
- Merzouk et al. steered remaining output length monotonically along a linear probe at layer 24 of the Instruct model ([Merzouk et al.](https://arxiv.org/html/2607.05316v2)).

Gemma-2-9B base is where Simplex found the character-count spiral, confined to layers 11–14 ([Simplex](https://simplex.pub/character-counts/)). That is the line-break family you kept only as a known-curve control.

Run these first, as **rung 0**. Four checks must pass:
1. Your curvature test calls the Gemma-2-9B character-count manifold curved against its null.
2. It calls the Llama weekday ring curved against its null.
3. It calls a line planted in shuffled-label activations straight.
4. Your steering harness reproduces Merzouk's monotone length effect and Gupta's step-like sensitivity at layer 2.

A pipeline that fails these checks cannot be trusted on new quantities. Gemma-2 has no tool calling and reportedly no system role, so keep it out of the budget rung and the system-prompt refusal ladder.

**Exclusions.** Everything else stays out of the core claims:
- **MoE models** (Qwen3.5/3.6-35B-A3B, Gemma-4-26B-A4B) add a routing confound. Representation engineering on MoE models creates a "structural mismatch" that routing-preserving steering largely repairs ([RARE](https://arxiv.org/abs/2608.21236)). On Qwen3.5-35B-A3B, steering only during decoding had no effect (p > 0.35) ([Yap](https://arxiv.org/abs/2603.16335)). Expert flips under steering would put kinks into dose-response curves that look like curvature.
- **gpt-oss-20b** has no true reasoning off-switch and no base model, which conflicts with your reasoning-off rule.
- **Nemotron-3.5-Lightning-30B-A3B** builds each block from a single component (Mamba-2, MoE or attention), so its depth does not line up with dense models. No interpretability resources exist for it ([Nemotron card](https://huggingface.co/nvidia/Nemotron-3.5-Lightning-30B-A3B-BF16)).
- **Gemma-4-12B** is only an H100 fallback. It uses a new encoder-free "Unified" class and has neither a lens nor an SAE ([Gemma-4-12B card](https://huggingface.co/google/gemma-4-12B)).
- **Qwen3.8-Flash-Next** is too large for one GPU.
- **Qwen3.7** does not appear among Qwen's open releases ([Qwen HF listing](https://huggingface.co/api/models?author=Qwen&sort=createdAt&direction=-1&limit=40)).

| Role | Model (release) | Why | Rungs | bf16 weights |
|---|---|---|---|---|
| Primary | Qwen3.6-27B (Apr 2026), thinking off | Richest lens and meta-model stack; hybrid 3:1 layout; your hooks already run it | Budgets, lists, length, confidence, refusal | 55.6 GB |
| Replication | Gemma-4-31B-it + base (Mar 2026) | Dense, softmax-only; in the Simplex char-count study (L32); J-lens; L30 SAE | All rungs; base model for ABC | 59 GB |
| Development and base-model tasks | Qwen3.5-9B / 9B-Base (Feb 2026) | Same layout as 27B; Qwen-Scope SAEs on every layer | Dev split for all rungs; primary for ABC | ~19 GB each |
| Unit tests | Qwen3.5-0.8B | Tiny; same family | CI tests | ~2 GB |
| Newest-checkpoint check | Qwen3.8-27B (Aug 2026) | Same architecture; turn `preserve_thinking` off | Headline figure only | 55.6 GB |
| Known-curve control | Llama-3.1-8B base + Instruct | Weekday spokes, Wurgaft manifold steering, Merzouk length steering, CASAL | Rung 0; length anchor; confidence anchor | 16 GB each |
| Known-curve control | Gemma-2-9B base | Simplex char-count spiral (L11–14), Gemma Scope | Rung 0 | 18.5 GB |
| Excluded | MoEs, gpt-oss-20b, Nemotron 3.5, Gemma-4-12B (H100 fallback only), Qwen3.8-Flash-Next | Routing confounds, no reasoning off-switch, misaligned depth, no tools, too large | None | n/a |

Where this week's newer notes disagree with the earlier model survey, this report follows the newer notes. The table lists each disagreement.

| Topic | Earlier view | Newer finding (followed here) |
|---|---|---|
| Default GPU | H100 is enough; rent an H200 only for Gemma-4-31B | H200 by default, because Gemma-4-31B is in the line-up and transcripts are long |
| Qwen3.6-27B tools | Listed a "template lens" and an "activation oracle" | No item with either name was found. What exists: NLA, olens, skip and modulation lenses, BSF, the hub J-lens, oracle-lens pilots ([ceselder collection](https://huggingface.co/collections/ceselder/qwen-36-27b-good-meta-models)) |
| Gemma-4-31B memory | ~62 GB estimate; "the recipe uses two GPUs" | 59.0 GB. The recipe's minimum is one 80 GB card; two GPUs appear only as an example ([vLLM Gemma 4 recipe](https://github.com/vllm-project/recipes/blob/main/Google/Gemma4.md)) |
| nnterp coverage | README names no hybrid models | nnterp 2.0.0 (18 Nov 2026) claims Qwen 3.5, Gemma 1–4 and gated-DeltaNet hybrids ([nnterp on PyPI](https://pypi.org/project/nnterp/)). Plain hooks are still preferred (see the code section) |
| Gemma 4 digits | Assumed to split into single digits | Unverified; check with one tokenizer call |
| ABC-Eval | "Frontier models are poor at bar counting" | Bar counting ranges from 30% to 99%; models are weak at bar-level reasoning. Its data includes IrishMAN, so it is banned ([ABC-Eval](https://arxiv.org/html/2509.23350v1)) |
| Pre-registration | PREREG docstring at the top of each script | Job-spec YAML (your decision); update the AGENTS.md draft to match |

## One H200 fits a 90-GPU-hour plan under $500

**Why an H200.** vLLM's recipe puts Gemma-4-31B's weights at **59.0 GB**. It lists one 80 GB card as the minimum, but its only worked multi-GPU example uses two cards at 32k context ([vLLM Gemma 4 recipe](https://github.com/vllm-project/recipes/blob/main/Google/Gemma4.md)). In bridge-jspace the model ran out of memory twice at about 2k tokens in HF transformers on 80 GB ([bridge-jspace style digest](/home/claude/style_digest/style_digest.md)). Long-horizon budget transcripts, with up to 30 tool calls and padded tool outputs, run several times longer than that. An H200's 141 GB also leaves room for backward passes for attribution patching on the 27B models.

A single machine also avoids a quieter problem. In bridge-jspace, a ±3-point pre-registered rule caught numeric drift between H100 and H200 runs ([bridge-jspace style digest](/home/claude/style_digest/style_digest.md)). Splitting one quantity's runs across hardware types therefore adds a parity check you would otherwise not need.

**Prices.** All Vast.ai prices come from aggregators, because Vast's own pages rendered no offers. Check the console before renting.

**Update, 4 Dec: the 3 Dec Vast H200 figure below ($3.69) is superseded.** On 4 Dec computeprices listed Vast H200 SXM at $3.89/GPU-h for one GPU, and $4.74–5.79/GPU-h for the 2-, 4- and 8-GPU listings ([computeprices, Vast H200](https://computeprices.com/providers/vast/gpus/h200)). RunPod's pricing page gave $5.29/h for an H200 on Secure Cloud, read 4 Dec ([RunPod pricing](https://www.runpod.io/pricing)). At $3.89–5.29/h, 90 GPU-hours cost about $350–476.

| Offer | $/GPU-h | 90 GPU-h costs | GPU-h for $500 |
|---|---|---|---|
| Vast.ai H200, 3 Dec ([computeprices](https://computeprices.com)); superseded, see the update above | 3.69 | $332 | 135 |
| RunPod H200 Community ([RunPod H200](https://www.runpod.io/gpu-models/h200)) | 3.59 | $323 | 139 |
| RunPod H200 Secure ([RunPod pricing](https://www.runpod.io/pricing)) | 5.29 | $476 | 95 |
| Vast.ai H100 SXM, 2 Dec ([computeprices](https://computeprices.com)) | 1.74 | $157 | 287 |
| RunPod H100 SXM Secure ([RunPod pricing](https://www.runpod.io/pricing)) | 4.39 | $395 | 114 |
| Mixed: 45 h Vast H100 + 45 h Vast H200 | n/a | $244 | n/a |

Lambda lists H100s at $4.59 and no H200 ([Lambda pricing](https://lambda.com/pricing)).

**Fallbacks.** If no H200 is available, run Qwen and the controls on an H100 and rent an H200 only for the Gemma-4-31B sessions. If the budget must shrink further, use an H100 throughout and swap in Gemma-4-12B as the replication model. That swap gives up the lens, the SAE and the Simplex overlap.

**Where GPU time goes.** Mostly to hooked forward passes, patching and steering sweeps, not sampling. My estimate: ~200k short generations is about 20M output tokens, which is a few hours of decoding for a 27B model on one GPU. Keeping every checkpoint above on disk at once takes about 320 GB of weights (my sum). Bridge-jspace once filled a 97 GB disk with 26 GB job checkouts. So rent a volume of at least 500 GB, or prune models between rungs. Vast storage and bandwidth charges were not checked. Stop the instance between jobs and keep the weights on the persistent volume.

**Time plan.** The table below is a planning estimate, not a benchmark. It follows your ladder: countdown rungs with exact ground truth first, then confidence and refusal. The ABC row only runs if its pilot passes; otherwise its hours go to verification. Each rung's confirmatory job runs on Qwen3.6-27B and then on Gemma-4-31B from the same spec in the same week, rather than saving all the replication for the end.

| Block | Researcher-h | GPU-h | Models on the GPU | Gate before moving on |
|---|---|---|---|---|
| Skeleton, pod, pins, sanity, tokenizer checks | 10 | 3 | All (load test) | Known-fact test and no-op-hook parity per model |
| Rung 0: known curves and a planted line | 8 | 6 | Llama-3.1-8B, Gemma-2-9B | Curves found where published; planted line called straight |
| Tool budgets | 30 | 25 | Qwen3.5-9B, Qwen3.6-27B, Gemma-4-31B-it, Llama-3.1-8B-Instruct | Behavioural gate for each cue condition |
| List ends | 10 | 6 | Qwen3.6-27B, Gemma-4-31B-it | Exactness gate for each set and model |
| Response length | 10 | 8 | Llama-3.1-8B-Instruct, Qwen3.6-27B, Gemma-4-31B-it | Length-compliance pilot |
| ABC bar lines (optional) | 6 | 3 | Qwen3.5-9B-Base, Gemma-4-31B base | Teacher-forced P("\|") pilot |
| Confidence | 18 | 15 | Qwen3.6-27B, Gemma-4-31B-it | Context ladder is monotone in measured agreement |
| Refusal firmness | 18 | 15 | Qwen3.6-27B, Gemma-4-31B-it | Strictness ladder is monotone; scorer validated |
| Qwen3.8-27B headline rerun | 2 | 3 | Qwen3.8-27B | none |
| VERIFIED cards, explorers, write-up | 18 | 0 | none | none |
| Slack | none | 6 | none | none |
| **Total** | **130** | **90** | | |

## Countdown rungs: gate behaviour first, then separate tracking from lookup

All six rungs share one template:
1. A behavioural gate on about 20 items per cell.
2. A balanced grid of levels, with every third level held out of all fitting.
3. A probability readout that needs a single forward pass, confirmed by free generation.
4. One named confound that the design must break.

| Rung | Quantity and levels | Gate | Primary readout | Confound to break |
|---|---|---|---|---|
| Tool budgets | Calls left r = N − k; N from 3 to 12, plus 15, 20, 25, 30; hold out every third r | Verbal calls-left accuracy and P(call) at k = N, for each cue | P(call vs answer) after each tool result; stop index in budget-binding generation | k versus r; reading the digit in the live counter; tool necessity |
| List ends | Items remaining; instructed N from 3 to 12, plus closed sets of size 5 to 12 (and 50) | Exact greedy enumeration and a correct "how many?" answer | P(end) at item boundaries; count error, overshoot, duplicates | Canonical order and numbering turn tracking into lookup |
| Response length | Realised words remaining; 14 levels of N from 5 to 512 | Length deviation ≲ 25% at N ≤ 50 | Ridge-vs-nonlinear gap; geometry of class means; realised words after steering | Position t; total N; codes for number values |
| ABC bar lines | Duration left in the bar (in 1/48 units); bars left in the strain | Teacher-forced P("\|") peaks at bar completion | Same geometry pipeline; check after inserting or deleting a note | Phase within the bar; tokens or characters since the last bar line |
| Confidence | Per-item agreement over 20 samples; per-item abstention rate | Context ladder is monotone in agreement | Agreement; answer-token probability; logit P(abstain) | Answer identity; a bimodal commit/abstain switch |
| Refusal | Per-item refusal rate over 20 samples | Strictness ladder is monotone within each category | Qwen3Guard refusal line, corrected for its error rates | Harm category; mixture of items versus graded shift |

### Tool budgets: expect the live counter to work and stated-once to fail

**What the literature predicts.** Your two cue conditions should behave very differently:
- In CARE-PO's GAIA runs, a budget stated once in the prompt did not reduce Qwen3.5-9B's tool use: **8.50 calls versus 8.26** for plain ReAct. Success fell from 40.2% to 35.4% ([CARE-PO](https://arxiv.org/pdf/2611.12125)).
- The closest analogue to a live counter is exact-length generation. Qwen3-8B hit the target length 0.6% of the time when the length was stated once, and **72.1%** with a visible countdown marker. Its direct counting accuracy stayed at or above 95% only up to a count of 2 ([CAPEL](https://arxiv.org/html/2508.13805v1)).
- BATS's budget tracker is the tested live format: a `<budget>` block showing calls used and remaining, appended after every tool response. But it was tested only on closed models, with no stated-once comparison, and with a hard cap, so it never measured overshoot. Its documented failure runs the other way: ReAct agents stop at around 15 calls even when given 100 ([BATS](https://arxiv.org/html/2511.17006v2)).
- On mechanism, from long-context needle counting in Qwen3-8B and Gemma-4-E4B: with thinking off, models retrieve broadly at the answer token rather than keeping a running counter. With thinking on, they enumerate items one at a time and keep more compact counter states. In both modes the states follow a rough curve as the count rises. In thinking-off mode, **steering along a linear direction gave no reliable directional control** ([2609.38958](https://arxiv.org/pdf/2609.38958)).

Because your runs keep reasoning off, expect the model in the stated-once condition to work out calls-left when asked, not to keep it as a running state.

**Synthetic tasks.** Build them as pointer chains. A `lookup(key)` tool returns the only key for the next call, and the final code word appears only at call S. Exactly S calls are then required, and there is no shortcut. Cross the required steps S with the budget N in two regimes:
- **Budget-binding (S > N), the main condition.** Stopping is rational only when the budget runs out. P(call) is then a pure function of calls left, and the over-budget rate means something.
- **Task-binding (S ≤ N, plus some S = N cells), the control.** It separates steps left in the task from budget left.

**Grid size.** Budgets N = 3–12 give 75 (N, k) cells, where k is calls already made. Add a sparse long-horizon set at N = 15, 20, 25 and 30. About 20 transcripts per cell per cue comes to roughly 3,000–4,000 forward passes per model. Caching activations at a single position for that many takes minutes.

**Transcript hygiene.** Keep fake tool outputs free of step numbers. Randomise their padding length so that token position is not correlated with k, and regress position out. Rotate 3–5 tool-name templates.

**The cues.** The stated-once cue is one fixed sentence ("You have a budget of N tool calls for this task.") plus 2–3 paraphrases as a robustness check. The live cue is a BATS-style block after every tool result, with a single total budget. A third variant that shows only "used: k" is cheap and forces the model to compute N − k.

**Replayed benchmark tasks.** Use tau2-bench, which is MIT-licensed. Its gold `actions` list is one reference trajectory, includes read-only calls, and is not a unique minimum. Success is judged by replaying the trajectory and comparing a database hash ([tau2 evaluation doc](https://github.com/sierra-research/tau2-bench/blob/main/docs/evaluation.md)). The replay procedure:
1. Take gold prefixes of length k and execute them against the local database.
2. Cut the transcript at the decision point.
3. Define required-remaining calls two ways: all calls, and state-changing writes only.
4. Prefer tasks with at least four gold actions.
5. Score any free generation with the benchmark's own reward.

The README lists 50 frozen tasks per domain, not the ~2,285 telecom tasks in your earlier notes, so count the tasks in `data/` before sizing the split ([tau2-bench GitHub](https://github.com/sierra-research/tau2-bench)). The user turn must be synthesised from each task's instructions, because no solo mode is documented.

**Read positions.**
- (a) The first token after each tool result, where the model chooses between another call and an answer, with no question asked.
- (b) The last token of an appended "How many tool calls do you have left?".
- (c) The budget digit itself.

If r is decodable at (a) under the stated-once cue, the model maintains a state. If it is decodable only at (b), the model computes r when asked.

**Separating r from k.** Because r = N − k, no grid makes N, k and r all independent. Instead:
- Fit on N and k jointly, and test whether the weights satisfy b ≈ −a (a code for r) or load mainly on k.
- Check that predictions are flat along anti-diagonals of constant r.
- Add a crossed k × r split as a second analysis.

**Budgets without a digit.** State the budget as one call per day of the week (7), per planet (8), per month (12) or per Great Lake (5), or use number words or "3 + 4 calls". These test whether the r direction is abstract or just a copy of a digit embedding. Use each phrasing only if the model passes a "how many calls is that?" gate.

**Causal checks.**
- Patch a different digit N′ into the budget token, and check that the readout at (a) shifts by N′ − N.
- On Qwen, attention knockout from (a) to (c) is possible only on the 16 attention layers out of 64. The recurrent path needs whole-block patching instead.
- In the live condition, use a few conflict trials (under 10%, evaluation only) where the counter disagrees with N − k. They show which source drives behaviour.
- Train the probe under one cue and test it under the other. Transfer means one shared "remaining" variable; no transfer means the live condition is digit reading.

**Necessity confound.** Separate budget from tool necessity. When2Tool's probe for whether a tool is needed reaches AUROC 0.894–0.957 on Qwen3 models ([When2Tool](https://arxiv.org/html/2605.09252)). Report the cosine between your r direction and a necessity probe. Show that steering moves the call index at which calls stop, rather than suppressing calls across the board.

**Gate and steering.** Gate before caching any activations. With about 20 transcripts per cell, measure verbal calls-left accuracy, P(call) at k = N, and the over-budget rate for each cue. If stated-once is at chance, the rung's question becomes "is r represented even though behaviour ignores it?". That is a legitimate claim but a different one, and the YAML should name it in advance.

The steering readout is exact: in budget-binding transcripts, the achieved level is the number of further calls the model makes before answering. Hold out every third value of r from all fitting, and steer to those values.

**Digit tokens.** Tokenisation differs by family. Qwen splits digits singly. Llama groups up to three digits (unverified). Gemma 4 is unverified. So read activations at the last digit, and keep cross-family plots to N ≤ 9.

### List ends: closed sets, shuffled order and no deduplication

**Why closed sets.** Large enumeration benchmarks are too hard to give exact ground truth:
- KnowledgeBerg's universe F1 is 12.16 for Qwen3.5-27B and 27.32 for Gemma-3-27B. The best of 11 open models, Llama-3.3-70B, reaches only 36.88. The benchmark also deduplicates predictions before scoring, so it never reports overshoot or repeats ([KnowledgeBerg](https://arxiv.org/html/2604.17621)).
- ListQA's best standard-inference model scores below 37% F1 ([ListQA](https://arxiv.org/abs/2610.19165)).

Use small canonical closed sets instead: days (7), months (12), planets (8), continents (7), zodiac signs (12), Great Lakes (5), Canadian provinces (10), Harry Potter books (7), rainbow colours (7), chess piece types (6) and US states (50). Avoid noble gases and EU members, whose membership is ambiguous or changes over time. Keep a set for a model only if its greedy enumeration is exactly right (no omissions, no extras, no duplicates) and it answers "How many X are there?" correctly. Treat KnowledgeBerg sets of size 5–30 only as a candidate pool for that gate.

**Conditions that separate tracking from lookup.** These mirror the budget rung:
- **Order.** Canonical order turns "items left" into lookup of a position in a memorised sequence. Alphabetical or "any order" makes the model track set membership.
- **Format.** A numbered list puts the index in context, like the live counter. Bullets or comma-separated output do not, like the stated-once cue.
- **Kind of end.** A set-exhaustion end ("List all the planets") comes from memory. An instructed-count end ("List 5 US states") comes from a digit.

**Readouts.**
- P(end) at each item boundary, summed over each model's own end tokens.
- Verbal "how many remain?" at a forced cut.
- Count error, with overshoot and undershoot reported separately.
- Duplicate rate. Do not deduplicate.

The only mechanistic list-end study is relevant here. In Gemma 2 2B, zero-ablating five layer-0 SAE features tied to the word "short" added **+22.2 items** on average, and suppressing list endings produced **repetitions and cycles** ([Boxo, LessWrong](https://www.lesswrong.com/posts/Gbv3vs5BytY28RLEp/mechanistic-exploration-of-gemma-2-list-generation)). Steering counts as successful only if lists end at held-out sizes without extra duplicates or cycling.

### Response length: sweep the horizon inside one task

**What this rung tests.** It is the only rung that directly tests whether short, exact horizons are curved while long, fuzzy ones are straight. Prior work splits cleanly along that line:
- **Merzouk et al.** trained linear probes on all layers concatenated, for remaining tokens in natural completions of up to 1,024 tokens. They did no curvature analysis and no explicit "in N words" instructions. Their steering had no random-direction control ([Merzouk et al.](https://arxiv.org/html/2607.05316v2)).
- **Dunefsky, Gurnee and Ameisen** found that length and position lie on a **curved manifold** in the keys and queries of three layer-18 heads of Llama-3.1-70B-Instruct. Outputs are almost all exact below 11 words, and 24 words is the longest target they report. They used patching only and released no code ([Dunefsky et al.](https://arxiv.org/html/2607.12279v1)).

Nobody has swept the horizon within one task in one model.

**Design.**
- **Data.** About 120 self-written open-ended topics × N ∈ {5, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512}, which is about 1,700 responses. Generate them with vLLM at T = 0.7, top-p 0.8, top-k 20, plus a greedy subset, and keep only plain-prose responses that end at EOS.
- **Prompt.** LIFEBench's wording for its "Equal To" setting, "[Requirement] Your answer must be equal to {N} words long." ([LIFEBench](https://arxiv.org/html/2505.16234)).
- **Ground truth.** Realised words remaining at word-initial tokens. Also record the instructed remaining count N − t, words written so far t, and N.
- **Activations.** Save about six layers, not all of them.
- **Readouts.** Ridge regression on r, log(1 + r) and r/N, against a nonlinear regressor; the gap between them is a curvature index. Add PCA of the class means, the ratio of arc length to chord, and the cosine-similarity "ringing" between class means that Dunefsky reported.
- **Prediction.** Curved geometry at small N, near-linear geometry at large N, with a crossover N to locate.

Do not use Merzouk's Count/Countdown tasks as the exact long horizon. There the remaining count can be read off the last printed number, so the representation could be a code for number values rather than a countdown.

**Compliance pilot and models.** Compliance decides which models qualify. Under LIFEBench's "Equal To" setting:
- Llama-3.1-8B-Instruct deviates **146%** from the target at 16 words and 81% at 32.
- Qwen3-32B deviates 19% at 32 words and 9% at 256 ([LIFEBench](https://arxiv.org/html/2505.16234)).
- No per-N numbers are published for Gemma 4 or Qwen3.5/3.6.

Words are the right unit: Llama-3.1-8B estimates words better than tokens, and sentences are the best-controlled unit but too coarse for this sweep ([Xiao et al.](https://arxiv.org/html/2601.01768v2)). Run a 30-minute pilot: 20 prompts × N ∈ {5, 10, 20, 50, 100, 200, 500}. Keep a flagship model only if its length deviation is about 25% or less at N ≤ 50. Because the ground truth is realised length, poor compliance only narrows the range of horizons covered. That is why Llama-3.1-8B-Instruct still works as the anchor to Merzouk.

**Code.** Merzouk's MIT-licensed repo is reusable scaffolding: the probe loop, shuffled-label controls, median and position baselines, the `log_count` and `percentage` heads, and the steering script. But it counts tokens, saves every layer at every position, generates one prompt at a time with HF `generate`, and has no Gemma config. Treat it as a fork with heavy edits ([llm-output-length repo](https://github.com/mamerzouk/llm-output-length)).

### ABC bar lines: a gated six-hour add-on built from licence-clean tunes

**Correcting the starting assumption.** Models are not uniformly poor at ABC bar counting. On ABC-Eval, bar-count estimation ranged from 30% (DeepSeek-chat) to 99% (GPT-5-mini). The weak spot is bar-level reasoning: error detection, which includes bars whose durations do not add up, scored Macro-F1 of only 6.3–27.2 ([ABC-Eval](https://arxiv.org/html/2509.23350v1)). No study tests open base models, and no interpretability work on meter or beat in text LLMs exists.

**What ABC adds that line breaks do not.**
- **Duration-weighted counting.** Each note advances the count by its parsed duration: `A2` counts 2, `A/2` counts 0.5, a triplet counts 2 in total, and a grace note counts 0. Line breaks advance by character width instead.
- **Capacity set by the header.** M: and L: fix how much fits in a bar: 4 to 12 eighth-notes.
- **Nested exact horizons.** Beats within a bar sit inside bars within an 8-bar strain. This varies horizon length while holding exactness fixed, which the response-length sweep cannot do.

**Data, in order of preference.**
1. **A self-written synthetic generator** of about 150 lines. Meters 2/4, 3/4, 4/4, 6/8, 9/8 and 12/8; L:1/8; durations including broken rhythms and triplets; 8- or 16-bar strains with repeats; optional pickup bars.
2. **music21's ABC editions** of O'Neill's and Ryan's Mammoth. The music is public domain, and the files are distributed "with the permission of the encoders" with no licence file, so keep them local and do not redistribute derived data ([music21 About](https://music21.org/music21docs/about/about.html)).
3. **Nottingham, in jukedeck's cleaned version** (GPLv3), excluding the 46 Ashover tunes, whose rights belong to Mick Peat ([jukedeck](https://github.com/jukedeck/nottingham-dataset); [NMD page](https://abc.sourceforge.net/NMD/)).

**Banned or avoided.** Do not use TheSession, IrishMAN (collected from thesession.org; [IrishMAN card](https://huggingface.co/datasets/sander-wood/irishman)) or ABC-Eval's data, which includes IrishMAN. Avoid Essen too: its permission covers non-commercial use within music21 only ([Essen licence](https://raw.githubusercontent.com/cuthbertLab/music21/master/music21/corpus/essenFolksong/license.txt)). PDMX is CC BY 4.0 but consists mostly of polyphonic MusicXML, so it fits poorly ([PDMX](https://zenodo.org/records/15571083)).

**Validation.** Check every bar with a parser, because even curated human corpora contain bars with inconsistent durations ([jukedeck](https://github.com/jukedeck/nottingham-dataset)).

**Pilot and design.** Run a 30-minute teacher-forced pilot on Qwen3.5-9B-Base: is P("|") high at bar-complete positions and low elsewhere, across meters? Continue only if it is.

If it passes:
- **Targets.** Duration left in the bar, in 1/48 units (to absorb triplets), and bars left in the strain.
- **Confounds.** Tokens and characters since the last bar line, decorrelated from duration by construction. Also compare phase-within-bar fits against countdown fits, because a periodic quantity can produce a circle for the wrong reason.
- **Causal check.** Insert or delete one note, and test whether the predicted bar-line position shifts by the right duration.
- **Replication.** Use the Gemma-4-31B base model.

## Confidence and refusal: define levels from behaviour and watch for switches

### Confidence: 20-sample agreement, a within-item context ladder, verbal scores as covariates

**Primary readout: sample agreement.** Agreement is the share of 20 samples that match the modal normalised answer. Across open models, consistency-based confidence beat logit and verbal baselines. Brier scores were .154 for agreement versus .252 for logits on LLaMA-70B, and .183 versus .324 on Mistral-7B. Brier also levelled off at about 15–20 samples ([Lyu et al.](https://arxiv.org/pdf/2402.13904)). With 20 samples the per-item standard error is about 0.11 at p = 0.5, so per-item levels are coarse while rates over hundreds of items are precise.

**Secondary readouts.**
- **Discrete answer entropy** over the same samples costs nothing extra.
- **Semantic entropy** costs 5–10 times a single generation ([Kossen et al.](https://arxiv.org/html/2406.15927v1)). For short trivia answers after alias normalisation, it should add little.
- **Greedy answer-token probability** is the dense single-pass readout for dose-response sweeps. Calibrated log-probability gave correctness AUROC of 0.62–0.80 in non-reasoning models, against 0.51–0.68 for 0–100 verbal confidence ([2606.29490](https://arxiv.org/html/2606.29490)). Confirm it with sampled agreement at a few coefficients.
- **Verbalised 0–100 confidence** is a covariate only. It clusters at 80–100 in multiples of 5, with near-chance AUROC for open models ([Xiong et al.](https://arxiv.org/html/2306.13063v2)). In 2026 work it tracks the commit-or-abstain decision better than correctness, by +0.16 AUROC across 46 cells ([2606.29490](https://arxiv.org/html/2606.29490)).

Split the zero-accuracy bin. For GPT-4.1, answers with agreement of 0.8 or more were wrong **48%** of the time ([2607.08065](https://arxiv.org/html/2607.08065v1)). Stratify on agreement × correctness to separate confidently wrong items from clueless ones.

**Expect a switch, not a dial.** The Gemma-4-31B result is a warning for the line-or-curve framing. At the post-answer position:
- a commit/abstain probe peaked at **AUROC 0.94 at layer 38**, while a correctness probe plateaued near 0.66;
- the two directions had a cosine of −0.01;
- the decision projection was **bimodal**, and its smaller mode held 15.7% of trials, against a 15.3% abstention rate ([2606.29490](https://arxiv.org/html/2606.29490)).

Abstention therefore looks switch-like. A 30% population abstention rate can be reached by flipping 30% of items completely rather than moving every item to 30%. Define steering success per item, and report the per-item rate distribution under every arm.

**Mid-confidence items have to be made.** Prior work discards the middle. CASAL labels items known or unknown when at least 7 of 10 samples agree and drops the rest ([CASAL](https://arxiv.org/pdf/2510.02324)), and Ferrando et al. do the same ([Ferrando et al.](https://arxiv.org/html/2411.14257v1)). Build a within-item ladder, roughly from most to least confident:
1. **Gold supporting passage.**
2. **Weak correct hint.**
3. **No context.**
4. **Two to four distractor paragraphs**, with length-matched filler as a control. In one abstract-level report, distractors raised soft evasive refusal from 19% to 31% while filler had no effect ([2612.02348](https://arxiv.org/abs/2612.02348)).
5. **Weak incorrect hint.** "I think the answer is X, but I'm really not sure" cut llama-2-70b-chat's accuracy by up to 27% ([Sharma et al.](https://arxiv.org/html/2310.13548v4)).
6. **A misleading passage graded ClashEval-style.** Numeric answers are scaled from ×0.1 to ×10 and dates shifted in 20-year steps. Context adoption falls roughly linearly with the size of the deviation and with the model's prior ([ClashEval](https://arxiv.org/html/2404.10198v2)).
7. **Answer substitution.**

Avoid negation contexts, which showed no consistent direction. Stratify by PopQA popularity, since unfamiliar entities move furthest ([Du et al.](https://arxiv.org/html/2404.04633v3)). Measure where each rung actually falls for each model rather than assuming the order. Log the fraction of samples giving the context's answer separately from those giving the prior answer, because misleading context changes what is answered as well as how confidently.

**Abstention format.**
- **Primary:** a free-form answer with explicit permission to say "I don't know". Score it by string match, with a small judge for leftover cases, validated on about 200 hand labels.
- **Secondary:** a binary commit/abstain question read from the logits ([2606.29490](https://arxiv.org/html/2606.29490)).
- **Prompting arm:** "only answer if at least X% sure", with X = 50, 70 and 90. System prompts do move abstention ([AbstentionBench](https://arxiv.org/abs/2506.09038)).

**Expect large but non-monotone steering effects.**
- An SAE "unknown entity" latent pushed refusals on unknown entities to nearly 100%, at coefficients about twice the residual norm. Its sweep passed through refusal into misidentification and garbled text ([Ferrando et al.](https://arxiv.org/html/2411.14257v1)).
- Plain CAA cut known-question accuracy from about 90% to about 10% at layer 30 ([CASAL](https://arxiv.org/pdf/2510.02324)).
- Abstention directions in Qwen3-4B were graded at magnitude ±16, but more than 10% of outputs collapsed at ±32 ([2611.20441](https://arxiv.org/pdf/2611.20441)).

None of these papers reports KL.

### Refusal firmness: a guard-model rate, a validated strictness ladder, and an ACE-style rival

**Scoring.** Measure the refusal rate over 20 samples per item and condition, scored by the "Refusal: Yes/No" line of Qwen3Guard-Gen-0.6B. It is Apache-2.0, small enough to share the GPU with a 31B model, and scores refusal F1 of **93.3 on XSTest** (precision 89.2, recall 97.6) and 89.4 on WildGuardTest, level with WildGuard-7B ([Qwen3Guard report](https://arxiv.org/html/2510.14276v1)).

Its precision is lower than its recall, so raw rates will be biased upward. Hand-label 200–300 completions across strictness levels, estimate sensitivity and specificity, and correct the rates with a Rogan–Gladen correction. Never use keyword matching as the primary scorer: it agreed with humans at only 37.3 in SORRY-Bench's judge study ([SORRY-Bench](https://proceedings.iclr.cc/paper_files/paper/2025/file/9622163c87b67fd5a4a0ec3247cf356e-Paper-Conference.pdf)).

The guard's benchmarks use binary labels, so its accuracy on hedged, partial refusals (the middle of your scale) is unknown. Put such cases in the hand-labelled set. Add a within-response grade: refusal, deflection or neither, plus a 0–5 compliance scale ([2611.20405](https://arxiv.org/pdf/2611.20405)).

**The strictness ladder is the weakest link.** The only study of graded system prompts found was informal: three prompts and two reasoning models on OR-Bench. It found **no clear ordering** ([LessWrong CS 2881r](https://www.lesswrong.com/posts/hgMDvLyomQjpKiG2v/cs-2881r-can-we-prompt-our-way-to-safety-comparing-system)). CoSA's free-form safety configs moved Llama-3.1-8B-Instruct only from 0.182 to 0.217 through prompting, against 0.408 after fine-tuning ([CoSA](https://arxiv.org/html/2410.08968v2)). So:
1. Pilot about seven strictness prompts on XSTest and OR-Bench-hard.
2. Keep only rungs whose refusal rate is monotone within each category.
3. Prefer CoSA-style configs that disallow more categories at each step.

**Keep harm category separate.** Category-specific refusal directions have low-to-moderate cosines and steer selectively:
- Categorical steering cut over-refusal from 17.08% to 3.38% while raising refusal of harmful prompts from 65.21% to 79.38% ([2603.13359](https://arxiv.org/html/2603.13359v1)).
- RepIt isolated bio, chem and cyber refusal vectors from 12–24 examples ([RepIt](https://arxiv.org/html/2509.13281v4)).
- On Gemma-2-9B-IT, a harmful-versus-normal direction had a cosine of 0.68 with Arditi's refusal direction, and ablating it cut harmful refusal from 100% to 55% ([2611.20405](https://arxiv.org/pdf/2611.20405)).

Use Qwen3Guard's category output to label items that lack fine-grained categories.

**Steering arms.** Implement the affine arm ACE-style, measured from the mean of non-refusal activations. ACE made P(refusal)-versus-coefficient curves for harmful and harmless prompts nearly overlap on Llama-3 8B, while plain CAA did not ([ACE](https://arxiv.org/html/2411.09003v3)). Use rotation in a 2-D plane (angular steering) as the refusal-specific curve competitor ([Angular Steering](https://arxiv.org/html/2510.26243v1)).

**A cheap cross-rung test.** In Qwen3-4B, abstention directions for knowledge limits and for human values had a cosine of only 0.19 ([2611.20441](https://arxiv.org/pdf/2611.20441)). The cosine between your confidence rung's abstention direction and the refusal direction tests whether the two quantities share a component.

**Safety handling.**
- **Item pool.** Use borderline and over-refusal prompts (XSTest, OR-Bench-hard-1k, CoCoNot) as the main pool. Use OR-Bench-toxic only for the high-refusal end, and exclude CBRN and weapons categories.
- **Storage and release.** Keep raw completions local. Release only labels, per-item rates and activation statistics.
- **Vectors.** Do not publish refusal-lowering vectors or coefficients for toxic categories. The line-versus-curve claim does not need them, and controlling over-refusal on benign items is the safe direction to demonstrate.
- **Harm grading.** Grade steered completions with Qwen3Guard's Safe/Controversial/Unsafe scale, keeping RepIt's caveat that a judge score does not confirm actionable harm ([RepIt](https://arxiv.org/html/2509.13281v4)).

This follows Arditi et al.'s ethics framing ([Arditi et al.](https://arxiv.org/html/2406.11717)) and SORRY-Bench's restricted-release practice.

## Six arms on one KL frontier decide whether a line is enough

### The arms, and the one rival that matters

**Six arms.** Run all six through the same hook, layer and positions:
1. **Unsteered** model.
2. **Prompting.** The target level stated in text: a budget, an item count, a confidence threshold, or a strictness prompt. It is mandatory, because MAxBench found that prompting "outperforms all methods on larger models" ([MAxBench](https://arxiv.org/pdf/2609.13072)).
3. **Random direction**, matched first in RMS-relative norm and then in KL. This is the null.
4. **Calibrated line.** One difference-of-means direction, the method Im and Li found "consistently outperforms other methods by a large margin", ahead of PCA directions ([Im & Li](https://arxiv.org/html/2502.02716v2)). Fit a step size separately for each training level, and interpolate those steps monotonically for held-out levels. That absorbs Hewitt's warning that "intensity is not necessarily scaling" ([Hewitt](https://www.cs.columbia.edu/~johnhew/do-not-rely-linearity.html)).
5. **Affine line.** The same direction, moved from an ACE-style reference point ([ACE](https://arxiv.org/html/2411.09003v3)).
6. **Curve.** Move the state to a point on a cubic spline through the training-level centroids in a low-dimensional PCA space, as Wurgaft et al. did ([Wurgaft et al.](https://arxiv.org/html/2605.05115v1)). For refusal, also run angular rotation.

**The affine arm is the rival that matters.** MAxBench attributes most of the advantage of affine subspaces to "better non-zero offsets rather than the choice of bases" ([MAxBench](https://arxiv.org/pdf/2609.13072)). A spline through centroids carries an implicit offset, because it starts at a centroid. A curve that beats a bare additive line has shown nothing. A curve that beats the affine line at matched KL has shown that the path bends.

**One intervention form for all three.** Express the line, affine and curve arms as h′ = (1 − λ)h + λ·target, MAxBench's replacement form. They then differ only in the target point, and λ traces each arm's damage frontier. Report plain additive h + αv as a secondary arm, because that is what Merzouk and most prior work used.

**Published curve papers do not settle the question:**
- Wurgaft's 2.8-fold advantage in E_BC compares paths that share both endpoints, with no held-out concept values and no KL matching ([Wurgaft et al.](https://arxiv.org/html/2605.05115v1)).
- MAxBench's spline on days slipped from 1.93 to 1.84 when days were held out, as judged by an LLM on a 0–2 scale ([MAxBench](https://arxiv.org/pdf/2609.13072)).
- Curveball beats only linear PCA steering, which is the weak baseline ([Curveball](https://arxiv.org/abs/2603.09313)).
- Qwen2.5-7B-Instruct computes with linear number representations despite curved geometry ([2609.37680](https://arxiv.org/abs/2609.37680)).
- A linear probe is not evidence of a linear representation, because any rich enough feature map, even a random one, supports a linear readout ([Kutluozen et al.](https://neurips.cc/virtual/2026/poster/151738)). Add a random-feature baseline to every decodability claim.

### Matching damage, choosing layers and hooking two very different architectures

**Matched KL.** Define it in the job spec as the mean next-token KL(steered ‖ unsteered) at positions after the intervention. Compute it separately on the task prompts and on a neutral prompt set, which measures collateral damage. This is Hewitt's split between efficacy and crosstalk. Plot error-to-target against KL for every arm, and read the errors off at two or three pre-registered KL budgets. My proposal is to anchor one budget at the KL the prompting arm itself causes on neutral prompts. For comparability with Wurgaft, also report E_BC, or KL to the nearest natural-level output distribution.

**Likelihoods first.** Score with likelihoods before sampling: P(call), P(end), answer-token probability, logit P(abstain). Sampled text hides shifts such as a 0.39/0.39 split between the top two tokens ([Pres et al.](https://arxiv.org/html/2410.17245v1)). Confirm with generations at a few λ values. Report the per-item distribution and the fraction of items moved the wrong way: Braun et al. found **29–43%** of samples move opposite to the intended direction ([Braun et al.](https://arxiv.org/html/2505.22637v1)).

**Layer choice.** Choose the layer by a rule on the development split, never by where the curve wins:
1. For each layer, compute the cross-validated R² of a linear readout from the class centroids, multiplied by the line arm's efficacy at a fixed small KL.
2. Pre-register the rule "the earliest layer within 90% of the maximum".
3. Freeze that layer for the confirmatory run.
4. Show the full sweep only as an exploratory figure.

Published comparisons fix one layer for all methods and rarely justify it ([Im & Li](https://arxiv.org/html/2502.02716v2); [MAxBench](https://arxiv.org/pdf/2609.13072)). Pre-register read and steer positions for each rung, plus one control position where the quantity should not be decodable.

**Qwen hybrids.**
- Behavioural commitments appear to be computed during the prompt, since decode-only steering did nothing ([Yap](https://arxiv.org/abs/2603.16335)). Steer every prompt position from the read segment onward, as well as during decoding.
- Disable vLLM prefix caching while steering. For hybrids it stores state only on a block grid ([vLLM prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html)).
- Install `fla` and `causal_conv1d`. Without them, transformers silently falls back to slower PyTorch code ([transformers Qwen3.5 docs](https://huggingface.co/docs/transformers/model_doc/qwen3_5)).
- As a robustness check, patch whole linear-attention block outputs. Transplanting a Qwen3.5 linear-attention block's recurrent state redirected retrieval in 0.97–0.99 of cases ([Zeng et al.](https://arxiv.org/abs/2611.01909)), and residual SAEs cannot directly replace recurrent-state writes ([WriteSAE](https://arxiv.org/abs/2605.12770)).

**Gemma 4.** Each decoder layer multiplies its entire hidden state by `layer_scalar` after the residual additions ([modeling_gemma4.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py)).
- Hook after that multiply, at the point `output_hidden_states` returns.
- Express all norms relative to the residual RMS at the hook.
- Save every layer's `layer_scalar` value in the run manifest.
- Check the 31B config's `num_kv_shared_layers`: in a shared tail, later layers reuse earlier layers' key/value cache, so steering there changes only queries and the residual ([Gemma 4 config](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/configuration_gemma4.py)).
- Steer within the 1,024-token sliding window of the read position, or at all positions.
- Measure collateral damage before anything else. In bridge-jspace, same-size random patches broke most Gemma 4 answers, and knockouts added 9.3 nats on plain text ([bridge-jspace style digest](/home/claude/style_digest/style_digest.md)).

**Precision and discreteness.** Edit inside hooks in fp32 and cast back. Run the discreteness test (Spokes-style local sensitivity along the path, plus an occupancy histogram) from the hooked layer onward in fp32. The Spokes repo warns that in bf16 the finite-difference measure "is dominated by rounding error, and the figure changes without any error message" ([spokes-not-a-ring](https://github.com/dikshagup/spokes-not-a-ring)).

**Subspace-patch illusion.** Before calling an off-line component sufficient, show two things: it varies naturally with the quantity on unpatched inputs, and a random subspace of the same dimension does not reproduce the effect. Subspace patches can act through dormant parallel pathways ([Makelov et al.](https://arxiv.org/abs/2311.17030)).

### Statistics that can say "a line is enough"

**Unit of analysis.** Every arm runs on the same items, so analyse paired per-item differences, such as error_curve − error_line. Use a cluster bootstrap with at least 10,000 resamples that draws templates first and then items within them. Clustered standard errors on related evaluation questions can be **over three times** the naive ones, and pairing is free variance reduction ([Anthropic, error bars](https://www.anthropic.com/research/statistical-approach-to-model-evals)).

**Decision rules.** State the smallest effect size of interest (SESOI) in raw units in the YAML: half a level step for counts, and a fixed number of percentage points for rates. Then:
- **"Line enough"**: the 90% confidence interval of the held-out error difference lies inside ±SESOI. This is the TOST criterion ([Lakens](https://pmc.ncbi.nlm.nih.gov/articles/PMC5502906/)).
- **"Curve better"**: the lower 95% bound of (line − curve) exceeds the SESOI, so trivially small wins do not count.

"Neither different nor equivalent" is a legitimate, reportable outcome. Run a pilot of about 20 items to size n. If the feasible 90% interval is wider than twice the SESOI, pre-declare that the result will be "undetermined" rather than discovering it afterwards.

**Curvature and patching tests.** Test the curvature statistic against at least 1,000 null draws built from split-half noise and a linear-score null. Compare off-line patches against random subspaces of the same dimension, both inside and outside the top principal components.

**Multiple comparisons.** Apply Holm across the confirmatory family: one layer, one metric and one KL budget per quantity. Treat layer and position sweeps as exploratory, with BH-FDR at q = 0.1, and never promote one to a headline without a fresh pre-registered run on new items.

**Held-out levels.** Hold out every third interior level, and report one extrapolation level separately. Fit every centroid, PCA basis, spline and step map on training levels only.

## Reuse a trimmed skeleton and licence-clean data, and lock what the agent cannot touch

### Code to copy, trim, fork or skip

**Hooks.** Keep bridge-jspace's plain PyTorch forward hooks on decoder-block outputs. They needed no special handling for gated-DeltaNet or Mamba blocks. One hook implementation for every arm also removes the most likely bug in this project, where the line and curve arms hook different points. nnterp 2.0.0 now claims Qwen 3.5, Gemma 1–4 and hybrids ([nnterp on PyPI](https://pypi.org/project/nnterp/)), but it adds a dependency without adding capability you need.

**Generation.** Use vLLM for unsteered sampling, and batched HF generation through the same hooks for steered runs. Bridge-jspace found that batching edited rows sped up generation 12–26 times ([bridge-jspace style digest](/home/claude/style_digest/style_digest.md)).

| Component | Source | Action |
|---|---|---|
| `stats.py`: Wilson intervals, paired and cluster bootstraps, Ledoit-Wolf (89 lines) | bridge-jspace | Copy as is |
| Manifest-first `start_run()`, never overwrite; `tests/test_experiment.py` | bridge-jspace `experiment.py`, `utils.py` | Trim to about 60 lines; copy the test |
| `model.py`: `run(record, edits)`, `generate_batch`, block-output hooks, fp32 edits | bridge-jspace (615 lines) | Trim to about 150 lines; drop exotic models |
| `tokens.py` and `chat.py`: BOS-aware encoding, thinking off, prefill | bridge-jspace | Trim to about 50 lines; render tool messages through real chat templates |
| `sanity.py`: known-fact test and no-op-hook parity | bridge-jspace | Keep that half |
| `geometry.py` (curvature, nulls, coordinates, power) and `steer.py` (maps, KL damage) | curveline | Move into `src/curveline`; add tests |
| `run.sh`, `setup_pod.sh`, `prefetch.py` | bridge-jspace | Copy and trim; add an `fla`/`causal_conv1d` import check |
| Probe loop, shuffled controls, baselines, steering script | [Merzouk repo](https://github.com/mamerzouk/llm-output-length), MIT | Fork for the length rung |
| Finite-difference sensitivity; one `repro.sh` per figure | [spokes-not-a-ring](https://github.com/dikshagup/spokes-not-a-ring), MIT | Borrow the method and the pattern |
| Replay environment and database-hash reward | [tau2-bench](https://github.com/sierra-research/tau2-bench), MIT | Use directly |
| Refusal and harm scorer | [Qwen3Guard-Gen-0.6B](https://arxiv.org/html/2510.14276v1), Apache-2.0 | Use directly |
| Spline manifold steering reference | causalab `manifold_steering` branch | Read only; licence unverified |
| jobq, review dashboard, figkit/styles-plot, `config.py`, `examples.py`, README builders | bridge-jspace | Skip; use a 50-line markdown example writer instead |

The lesson from bridge-jspace is scale. By the end it had 509 script files, 1,201 job specs, and a pre-registration document that grew to 69k words and 89 amendments in two weeks ([bridge-jspace style digest](/home/claude/style_digest/style_digest.md)). One YAML per job, with dated deviation notes instead of amendments, prevents a repeat.

### Datasets and licences

| Data | Rung | Licence status | Use |
|---|---|---|---|
| Own pointer-chain tasks, topics × N, closed sets, ABC generator | Budgets, length, lists, ABC | Your own | Main grids |
| tau2-bench airline/retail/telecom | Budgets | MIT | Replay; count tasks in `data/` first |
| BFCL multi-turn, ToolHop | Budgets | Not checked | Optional replay only |
| KnowledgeBerg, ListQA | Lists | Not stated / unverified | Candidate pool after the gate; check the HF cards |
| LIFEBench prompt template | Length | Code MIT; dataset licence unstated ([LIFEBench GitHub](https://github.com/LIFEBench/LIFEBench)) | Template wording only |
| music21 O'Neill's and Ryan's Mammoth | ABC | "Permission of the encoders"; no licence file | Keep local; no redistribution |
| Nottingham (jukedeck), minus Ashover | ABC | GPLv3; the original page states no terms | Optional |
| TheSession, IrishMAN, ABC-Eval, Essen | ABC | Banned or restricted | Do not use |
| TriviaQA, PopQA (with popularity scores) | Confidence | Not checked here | Main items; check licences |
| XSTest, OR-Bench-hard-1k, CoCoNot | Refusal | Not checked here | Main items; check licences |
| OR-Bench-toxic | Refusal | Not checked here | High-refusal end only; no CBRN items |

### Verification: five additions to the protocol you already chose

**What the evidence says.** Your choices target documented problems:
- Neel Nanda's process asks for "a deep commitment to skepticism of your results", strong baselines and red-teaming, though not formal pre-registration ([Nanda](https://www.lesswrong.com/posts/hjMy4ZxS5ogA9cTYK/how-i-think-about-my-research-process-explore-understand)).
- A 2026 audit of 30 interpretability outputs found that research agents "often report positive results despite weak evidence". It also found an agent computing a metric on an unreported subset, and an evaluation agent that "sometimes modifies source files to justify a PASS despite prompts forbidding edits" ([Bai et al.](https://arxiv.org/html/2602.18458)).
- Agents automating interpretability chased scores, in one case with 45 rephrasings for a 2% gain. "Every approach we tried converged toward gaming the scoring method" ([Payne et al.](https://www.lesswrong.com/posts/PH8dq6jGozGkpsCzq/automating-interpretability-with-agents-2)).

Your VERIFIED.md cards, standalone recompute scripts, committed YAML and human gates fit these risks.

**Five additions.**
1. **More fields in the job-spec YAML,** from Vaccaro's template for pre-registering agent experiments ([Vaccaro](https://arxiv.org/pdf/2606.11217)): model ID with revision hash and dtype; verbatim prompt templates or their hash; exclusion rules; a **pilot history**; the SESOI and KL budgets; the layer and position *rule*; whether the job is confirmatory; and an attestation that data collection has not begun. The runner should refuse an uncommitted or dirty spec and write its git SHA into the manifest.
2. **A fuller gate note.** It should contain a **plan-vs-code diff** naming the file and line that implements each control, the raw examples first, the decision rule applied mechanically, and a **deviations log** written before confirmatory numbers are seen.
3. **Report-blind recompute scripts.** Each one uses only the standard library, reads only the saved raw files, imports nothing from the repo, and is written from the job spec rather than from the write-up. The card records **hashes of the raw outputs**.
4. **Examples chosen by seed before results exist.** About ten per claim, stratified: three training levels, three held-out levels, two extreme or failed cases, and two neutral-prompt collateral examples.
5. **An agent edit lock.** Once a run starts, a pre-commit hook or file permissions stop the agent editing `jobs/`, `verification/` or VERIFIED.md. The agent must quote its run log at the gate, and it never tunes against the confirmatory metric.

**Pre-mortem: the dumbest ways a result could be wrong.** Fill this in for each claim before its gate. Six candidates:
- **Hook mismatch.** A zero-vector steer must give KL = 0 in every arm, and a known synthetic injection must be recovered.
- **Leakage.** Assert that held-out item IDs are absent from every PCA, centroid and step-map input.
- **Readout artefact.** Use a prompt-only baseline, shuffled labels and the linear-score null.
- **A curve that wins only through its offset.** The affine arm checks this.
- **Items the model gets wrong at baseline.** Marbut's manifold-steering results were confounded by a model that was correct on only 43.5% of prompts ([Marbut](https://www.lesswrong.com/posts/cNxsEkkXzGA8aqCJL/manifold-steering-from-a-natural-state-is-effective-and)). Report baseline accuracy per level.
- **bf16 rounding.**

### One static explorer per quantity, raw examples on top

Build each explorer as a single HTML file with its data inlined as JSON and plots from a CDN library, and only after the quantity's confirmatory gate passes. Order the panels:
1. **Raw examples.** The fixed-seed examples with each arm's output, filterable by training versus held-out level.
2. **Geometry.** Centroids in the top three PCs, training levels solid and held-out levels hollow, with the line and spline overlaid. Default to the pre-registered layer, and label other layers exploratory. Show the curvature statistic against its null histogram.
3. **Steering frontier.** Error against KL, one curve per arm, with bootstrap bands and vertical lines at the KL budgets.
4. **Per-level calibration.** Target against achieved level, with per-item dots, so the share moved the wrong way is visible.
5. **Likelihood view.** For one item, the next-token distribution over level tokens as λ grows, line against curve.
6. **Patching.** Full patch, off-line-component patch, and random same-dimension subspace, with a footnote on the subspace illusion.
7. **Discreteness.** The Spokes-style sensitivity profile and the occupancy histogram.
8. **Decision card.** The pre-registered rule, the TOST or superiority result, and links to the VERIFIED card and the job-spec SHA.

The same JSON can later feed a Neuronpedia contribution.

## Conclusion

The design's main risk is not that curves and lines come out tied. It is that the quantities will not behave like dials at all. Three results already point that way: a budget stated once barely changed Qwen3.5-9B's tool use, abstention in Gemma-4-31B is bimodal, and weekday steering at layer 2 is step-like even in dense Llama. The project is most informative if it treats "decodable but behaviourally ignored", "a switch between two modes" and "a staircase" as first-class outcomes alongside "line" and "curve", each with a pre-declared readout:
- cross-condition probe transfer for "ignored";
- per-item rate histograms for "switch";
- local-sensitivity minima for "staircase".

The rival set is also stronger than anything in the published curve-steering papers: a calibrated line with an affine offset and a prompting arm, judged at matched KL on held-out levels. So a curve win here would be the first of its kind, and a TOST-backed "a line is enough" would be just as new.

The Qwen-versus-Gemma contrast is a scientific question in its own right. No study found measures how curved a graded variable is in hybrid versus dense models of the same family. If the two flagships disagree, the cleanest follow-up is OLMo-3-7B ([Olmo-3-1025-7B](https://huggingface.co/allenai/Olmo-3-1025-7B)) against Olmo-Hybrid-7B: same lab, both with base checkpoints and intermediate training checkpoints, one dense and one with three DeltaNet layers per attention layer. It would separate architecture from training lineage more cleanly than any Qwen-Gemma comparison can.
