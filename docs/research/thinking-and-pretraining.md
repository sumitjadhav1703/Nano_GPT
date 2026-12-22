# Thinking and more pretraining

Sumit asked on 22 December 2026:
- Can our model "think" before it writes, as large models do?
- Would more pretraining on internet text help?
- Would a Mixture of Experts (MoE) trained from scratch help?
- Could distillation pass a big model's thinking to ours?

This document collects what the research says, what we measured, and the branches to try, with a rule for when to switch between them. It is a reference for future steps. Starting any long run still needs Sumit's approval.

## Short answer

1. **Yes, a small model can learn a short kind of thinking: a plan before the story.** Long hidden reasoning, as in Qwen3's thinking mode, does not help models below about 7B. It also costs minutes per story on a free CPU. A plan of 4 to 6 short lines does help small models and costs seconds. Our helper data already includes such a plan.
2. **More pretraining of the same 33M model is the weakest option.** It is limited by its size, not by how much it has read. A deeper own model (about 90 to 125M) trained on a TPU is possible for free, but it would still be far weaker than a Qwen3 model that is already trained.
3. **Distillation works best when the teacher and student share a tokenizer.** That is true for Qwen3-14B and the Qwen3 students. For our own model, only the teacher's text can be passed on, not its token probabilities.
4. **A Mixture of Experts would not fix our failures.** It stores more facts for the same compute, but our stories fail on logic, roles and endings, which follow the active size and depth, not the number of experts.
5. **The data is the real bottleneck.** A reader found only 31 of 100 helper pairs fully true. Thinking, more pretraining and distillation all need true data first.

## What thinking means for a story model

There are two kinds of thinking:

| Kind | What it is | Length | Example |
|---|---|---|---|
| Long reasoning | The model talks to itself before answering, as in Qwen3 thinking mode or DeepSeek-R1 | 500 to 3,000 tokens | "Okay, the user wants a bathtub that refuses... let me check the word count..." |
| Short plan | Who is who and 4 to 6 events in order, then the story | 40 to 100 tokens | "Mia, a girl; Pip, a bird. 1. The wind takes the kite. 2. ..." |

For stories, the short plan is the proven kind:
- **Plan-and-write** ([Yao et al. 2019](https://arxiv.org/abs/1811.05701)): small LSTMs that wrote a storyline first stayed on the title 38.5% of the time, against 16.3% without a plan.
- **Re3** ([Yang et al. 2022](https://arxiv.org/abs/2210.06774)): planning gave +14 points of coherence and +20 points of premise relevance. **DOC** ([2212.10077](https://arxiv.org/abs/2212.10077)) added 22.5 more points of coherence on top of Re3.
- **TinyStories-Instruct** ([Eldan and Li 2023](https://arxiv.org/abs/2305.07759)): 33M models followed summaries and required words given before the story. A one-layer model could not, so depth matters.

No study has tested plan-then-story against story-only below 100M parameters, so we have to measure that ourselves.

## What the research says about thinking in small models

- **Short reasoning helps small students; long reasoning hurts them.**
  - In [Li et al. 2025](https://arxiv.org/abs/2502.12143), long reasoning scored below short reasoning at every size up to 3B. For Qwen2.5-1.5B it was 27.0 against 34.2. Long reasoning only won from about 7B.
  - Mixing one long trace to four short ones lifted the 3B model above both.
- **Thinking can break simple rules such as word limits.** [When Thinking Fails](https://arxiv.org/abs/2505.11423) found that reasoning lowered IFEval for Llama-3.2-1B from 49.0 to 40.7. Attention moves away from the simple demands.
- **Qwen3's built-in thinking helps writing only a little at small sizes.** These are the [Qwen3 report](https://arxiv.org/abs/2505.09388)'s scores, thinking off against on:

  | Model | Creative Writing v3 | IFEval (strict prompt) |
  |---|---|---|
  | Qwen3-0.6B | 28.4 → 30.6 | 54.5 → 59.2 |
  | Qwen3-1.7B | 43.6 → 48.0 | 68.2 → 72.5 |
  | Qwen3-4B | 53.6 → 61.1 | 81.2 → 81.9 |

  Gemma-3-1B without thinking (52.8) beats Qwen3-1.7B with thinking. The training data matters more than thinking.
- **Reasoning must be trained, not only prompted.** In [TPO](https://arxiv.org/abs/2410.10630), Llama-3-8B fell from 24.9 to 17.3 when asked to think without training. After training on its own thoughts, it reached 52.5, against 48.4 for the same training without thoughts.
- **Distilled reasoning reaches models of 125M to 1.3B when the teacher gives many traces per request.**
  - SCoTD ([2306.14050](https://arxiv.org/abs/2306.14050)) sampled 30 traces per example; OPT-1.3B rose from 59.0 to 83.8 on QuaRel.
  - In "distilling step by step" ([2305.02301](https://arxiv.org/abs/2305.02301)), the rationale is used only in training, so it adds no cost when writing.
  - Most of this evidence is from math and question answering, not stories.
- **Hidden thinking does not pay off at our size:**
  - Pause tokens ([2310.02226](https://arxiv.org/abs/2310.02226)) help only if they are in pretraining too.
  - Coconut ([2412.06769](https://arxiv.org/abs/2412.06769)) scored below normal reasoning.
  - Recurrent-depth models ([2502.05171](https://arxiv.org/abs/2502.05171)) needed 800B tokens.
- **Self-correction fails below about 13B** ([2303.17651](https://arxiv.org/abs/2303.17651), [2310.01798](https://arxiv.org/abs/2310.01798)). Writing several stories and choosing with an outside checker does work ([2407.21787](https://arxiv.org/abs/2407.21787)). For us, that checker is the code in `storygpt/checks.py`.
- **Cost on the free demo.**
  - Qwen3-0.6B at 8-bit runs at roughly 13 to 20 tokens a second on one or two CPU threads, according to third-party benchmarks.
  - At that speed, a 2,000-token thought takes 2 to 4 minutes, which is not usable. A 60-token plan from our 33M model takes seconds.

## What the research says about more pretraining

- **More tokens at 33M give the smallest gain.**
  - Two published scaling-law fits ([Hoffmann et al.](https://arxiv.org/abs/2203.15556), [Epoch's refit](https://arxiv.org/abs/2404.10102)) put our model's loss limit mostly in its size.
  - Data repeated past about 4 passes adds little ([Muennighoff et al.](https://arxiv.org/abs/2305.16264)). We have about 567M unique tokens and already made about 5 passes.
  - In the illustrative fit, 5× more tokens at 33M gains about 0.25 of reducible loss. A 125M model on only 2.5B tokens gains about 0.41. These fits come from web text, so only the order carries over.
- **Our model has exactly the shape of SimpleStories-30M** ([2504.09184](https://arxiv.org/abs/2504.09184)): 10 layers, width 512, vocabulary 4,096.
  - TinyStories found that depth helps keep track of context and follow instructions, while width helps facts.
  - At 125M, deep and thin wins: [MobileLLM](https://arxiv.org/abs/2402.14905) scored 44.8 with 30 layers of 512, against 43.9 with 12 layers of 768. SmolLM2-135M uses 30 layers of 576.
- **Raw web text is risky for small models.**
  - It is harder for small models to learn than simple stories ([2510.13915](https://arxiv.org/abs/2510.13915)).
  - Junk data lowers how much knowledge a model can store ([2404.05405](https://arxiv.org/abs/2404.05405)).
  - Cosmopedia's synthetic stories did help common sense ([SmolLM blog](https://huggingface.co/blog/smollm)). The safer mix is world-knowledge stories plus a small, tagged share of FineWeb-Edu.
- **Pretraining alone does not teach request following.** Models trained on trillions of tokens are still weak at it: SmolLM2-360M-Instruct scores 41.0 on IFEval, Qwen3-0.6B 54.5.
  - The gains come from instruction data, preference training and distillation.
  - [Falcon-H1-Tiny](https://tiiuae-tiny-h1-blogpost.hf.space/) at 90M went from 40.8 to 50.1 on IFEval by putting 25% instruction data inside pretraining, and to 66.1 after DPO. That is the best recipe for a small own model.
- **Free compute.**
  - A Kaggle TPU v5e-8 has 8 chips of 197 TFLOP/s each and 16 GiB per chip ([Google](https://cloud.google.com/tpu/docs/v5e)), about 24 times a T4's peak.
  - No measured speed exists for models of 100 to 350M. At an assumed 15 to 30% of peak, a 125M model on 10.6B tokens needs about 5 to 9 TPU hours, against about 76 hours on two T4s.
  - The TPU code must be JAX: [PyTorch/XLA is deprecated](https://github.com/pytorch/xla) and its repository is to be archived in November 2026. Kaggle TPU queues can be long. Our earlier TPU job sat in the queue and was later cancelled.
- **Context length.** 512 tokens fit a request, a short plan and a 200-word story (about 360 tokens). The 300 to 600-word milestone needs 1,024. The model already uses RoPE, so [position interpolation](https://arxiv.org/abs/2306.15595) or a larger RoPE base late in training is cheap.
- **Licences.**
  - FineWeb-Edu: ODC-By. Cosmopedia: Apache-2.0. TinyStories: CDLA-Sharing-1.0. SimpleStories: MIT. Wikipedia: CC BY-SA 4.0.
  - TinyStories and SimpleStories were written by OpenAI models, so OpenAI's terms may also apply. Not checked by a lawyer.

## What the research says about a Mixture of Experts

In a Mixture of Experts, each layer's feed-forward block is split into several "experts", and a small router sends each token to one or two of them. The model holds more parameters, but each token uses only a few.

- **The gain comes from holding more parameters, not from routing.**
  - Against a dense model that uses the same compute per token, an MoE wins at every size tested, our size included.
  - Against a dense model with the same total parameters, dense ties or wins.
  - The closest study to ours trained on TinyStories (one author, not peer reviewed, [2605.13769](https://arxiv.org/abs/2605.13769)), with three seeds each:
    - dense model with equal compute: validation loss 1.6545;
    - MoE with 4 experts, 2 used per token (21.1M total, 14.8M active): 1.5788;
    - dense model with equal total size (21.1M): 1.5608.
- **Expected size of the gain at 33M.**
  - [Clark et al. 2022](https://arxiv.org/abs/2202.01169) tested dense bases of 15M and 25M with width 512, almost our shape. They recommend routing for any model up to 1.3B.
  - From their fitted law, 8 experts at 33M equal a dense model about 2.2 times larger, and 64 experts about 5.5 times. This is our calculation, and their losses were on web text.
- **An MoE helps memory, not reasoning.** This decides it for us.
  - In [Mixture of Parrots](https://arxiv.org/abs/2410.19034), more experts kept improving memorization, but reasoning stopped improving. Common-sense and math scores followed the active parameters.
  - [Nakamura et al.](https://arxiv.org/abs/2508.18672) found that at equal loss, more active compute gives better reasoning.
  - TinyStories found that instruction following depends on depth and plot coherence on width. An MoE adds neither.
  - Our failures are plot logic, roles, endings and plot rules: reasoning and consistency, not missing facts.
- **An MoE fine-tunes worse on small sets.**
  - After fine-tuning on StoryCloze, a dense 125M model scored 87.8 and a 15B MoE 80.3 ([Artetxe et al. 2021](https://arxiv.org/abs/2112.10684)).
  - In [ST-MoE](https://arxiv.org/abs/2202.08906), the sparse model lost to dense with 250 examples and won with 138,000.
  - Our request-following data will be a few thousand pairs.
- **Costs on a T4.**
  - PyTorch's fast grouped matrix multiply needs a newer GPU (SM 80 or later; the T4 is SM 75). A plain loop over experts is estimated at 1.3 to 2 times slower per token. Even OLMoE, with tuned kernels on H100s, lost 37% of its speed.
  - The T4 trains in fp16, whose range is narrower than bf16's, and Switch Transformer's bf16 run diverged without a float32 router. So it needs:
    - a float32 router;
    - a router z-loss of 0.001;
    - a load-balancing loss of 0.01;
    - starting weights scaled down 10 times.
  - Without balancing, routing at tiny scale collapses within about 100 steps.
  - Memory is not a problem: about 95M total parameters fits the T4 and the demo's 2.7 GB.
- **Turning our finished model into an MoE would not help much.** OLMoE found that an MoE trained from scratch caught up with one converted from an over-trained dense model after only 25% extra compute. Ours is over-trained too, at about 85 tokens per parameter.
- **Better uses of the same hours.**
  - Distillation: in [Gemma 2](https://arxiv.org/abs/2408.00118), a 2B model scored 60.3 trained alone and 67.7 distilled from a 7B teacher.
  - Deeper, thinner dense models: in [MobileLLM](https://arxiv.org/abs/2402.14905), 30 to 42 layers clearly beat 12 at 125M.
  - More unique data instead of five passes over the same data.
  - Qwen3 itself keeps every model up to 32B dense and trains the small ones by distillation.

**Verdict: do not train an MoE from scratch now.** It would take about 16 to 30 GPU hours, most or all of a week. The likely gain is about 0.05 to 0.08 in loss, and it lands on memorization rather than on the logic we need.

**If Sumit wants evidence anyway**, the smallest fair test is a pilot like the earlier learning-rate pilot. Each arm runs 2,000 steps on 120M tokens, on one T4, for about 0.3 to 0.5 GPU hours:
- A: the current dense model.
- B: an MoE with 8 experts of SwiGLU width 672, 2 used per token. It matches A's compute per token, has about 95M total parameters, and needs the four fixes above plus gradient clipping at 1.0.
- C: a deeper, thinner dense model of about 33M, such as 16 layers of width 416.

Log the speed, the validation loss and the load on each expert. Go on to request-following tests only if B beats both A and C by at least 0.03 in loss and loses no more than 30% of the speed.

## What we measured

| Evidence | Result | Where |
|---|---|---|
| Untouched Qwen3, blind review of 60 tuning requests | 0.6B 0, 1.7B 8, 4B 24, 14B 37; real stories 9 of 12 | [version 2 record](../version-2.md), size ladder |
| Helper pairs from open trial 2, read by an independent agent | 31 of 100 fully true | `artifacts/storygpt-v2/open-trial-2/pairs-key.json` |
| The helper's own yes/no checks on those pairs | Did not tell good from bad (AUC 0.52 for fit, 0.60 for logic) | the same |
| Pairs with a set place, against without | 7 of 42 true, against 24 of 58 | the same |

## Options, judged

| Option | Verdict | Why |
|---|---|---|
| Plan before the story, for every student, the 33M included | **Do** | Proven for stories, short enough for small models and the CPU demo. The helper data already holds plans |
| Several helper plans per request, used in training only | **Do, once data is true** | The step-by-step and SCoTD results. No cost when writing |
| The helper thinks while making data | **Testing now** (`storygpt-v2-open-think`) | Thinking should cut the logic slips the reader found. The student does not have to think |
| Qwen3 student with its own thinking mode on | **Measure, then probably no** | Small gain at 1.7B, and it can break word limits and is too slow on CPU. The side test `storygpt-v2-ladder-think` is ready |
| On-policy distillation from Qwen3-14B to a Qwen3 student | **Later, after SFT** | Large gains for little compute, and they share a tokenizer |
| Distillation of token probabilities into our own model | **No** | Different tokenizers; the cross-tokenizer methods give small gains. Adopting Qwen's 151k vocabulary would add about 77M parameters |
| More pretraining of the same 33M model | **No** | Limited by size; repeated data gives little |
| Raw web text for the 33M model | **No** | Dilutes a tiny model |
| A deeper own model, about 90 to 125M, 24 to 30 layers of 512, 1,024 context, pretrained on a TPU with stories, world-knowledge stories and 25% instruction data | **Possible branch; ask Sumit first** | The only free route to a bigger own model. It needs a JAX port and a TPU speed test first |
| Mixture of Experts, trained from scratch | **No, for now** | More stored facts for the same compute, but not better reasoning. It fine-tunes worse on small sets, runs slower on a T4 and is fragile in fp16. A 1.5-GPU-hour pilot against a deeper dense model can settle it if wanted |
| Pause tokens, Coconut, recurrent depth | **No** | No gain at our size without huge pretraining |
| Self-refine or self-checking | **No** | Fails below about 13B. Use code checks and best-of-n instead |

## Branches

Each branch can move on its own. When one is stuck, the switch rule says where to go next.

### Branch A, main line: a Qwen3 student that plans

1. Make true request, plan and story data with the helper (Phase C of the [research plan](improvement-research.md)).
2. LoRA SFT of Qwen3-4B and Qwen3-1.7B on request to plan and story.
3. Review on the tuning and dev requests. The gate is 20% of dev requests.
4. Then on-policy distillation or checklist DPO, and best-of-4 with code checks.

**Switch rules for the data:**
- At least 95 of 100 pairs must be fully true. If thinking reaches about 80 or more, tighten the checks and continue.
- If thinking stays well below 80, try these in order, one change at a time, with a 100-pair reading after each:
  1. Simpler specs: no set place, at most one demand besides length.
  2. A thinking judge with a checklist for each request in place of yes/no. It is trusted only if it agrees with the reader.
  3. A stronger helper, such as Qwen3-32B-AWQ split across both T4s.

### Branch B, own model: plan then story at 33M

1. Fine-tune the 33M model on the same true data, with the plan written before the story. This is about 1 GPU hour, using `cloud/train.py`.
2. Compare with the same fine-tune without plans. Change only that one thing.
3. If the plan helps, keep it for every own-model run. If neither passes more than a few dev requests, stop the 33M line: its size is the limit.

### Branch C, own model: deeper and pretrained on a TPU (ask Sumit first)

1. Smoke test: port `storygpt/model.py` to JAX, run 200 steps on the Kaggle TPU, and measure tokens per second. Check which TPU Kaggle offers.
2. If the speed is near the estimate, pretrain about 90 to 125M (24 to 30 layers of 512, context 1,024). Use our story corpus plus world-knowledge stories, with about 25% request and plan pairs mixed into pretraining. Then fine-tune on the true data.
3. Expect it to beat the 33M model, but not Qwen3-1.7B. It is worth doing only if Sumit wants a model trained from scratch more than the best possible stories.

### Branch D: the helper's own thinking

- `storygpt-v2-open-think` tests whether thinking makes the helper's pairs true.
- `storygpt-v2-ladder-think` measures Qwen3-1.7B and 4B with thinking on, on the 60 tuning requests. It waits for a free Kaggle GPU slot; Kaggle runs only two at once.

## Compute

| Work | Device | Hours (estimate) |
|---|---|---|
| Helper thinking trial, 200 tasks | 2×T4 | about 1 |
| Thinking side test for Qwen3-1.7B and 4B | 2×T4 | under 1 |
| True helper data, a few thousand pairs with thinking | 2×T4 | 6 to 10 |
| LoRA SFT of 1.7B and 4B | T4 | 3 to 6 each |
| 33M plan comparison | 2×T4 | about 1 |
| TPU smoke test | TPU v5e-8 | under 1 |
| 125M pretraining | TPU v5e-8 | 5 to 9, assumed |

## Open questions

- How long Qwen3's small models think, and how fast a TPU runs 100 to 350M models: nobody publishes these, so we must measure them.
- Whether a plan helps below 100M parameters: no study tests it.
- Whether Kaggle counts a two-T4 session as one quota hour. Our quota records suggest it does.
- Every reviewer so far is an AI agent. Sumit should read about 40 stories himself before the final test.

The full research notes, with every figure and link: [thinking in small models](notes/thinking-in-small-models.md) [pretraining on free hardware](notes/pretraining-on-free-hardware.md) and [Mixture of Experts](notes/mixture-of-experts.md).
