# MoE for a small from-scratch story GPT: research notes

Date: 22 December 2026. Question: would a Mixture-of-Experts (MoE) feed-forward layer help our dense StoryGPT (33.2M parameters, 10 layers, width 512, SwiGLU hidden 1,344, vocabulary 4,096, 2.835B target tokens = five passes over about 0.57B unique tokens, 7.95 h on 2x T4, 100,442 tokens/s, final validation loss 1.3068) write better request-following stories?

Our failures are plot logic, roles, endings and following plot rules, not grammar.

Every number below was read in the primary source unless marked **[unverified]** or **[derived]**. PDFs were downloaded from arXiv and their text was extracted locally.

---

## 1. Scaling at small size

### Switch Transformer (Fedus, Zoph, Shazeer 2021/2022), https://arxiv.org/abs/2101.03961
- Smallest dense baseline is T5-Base, **223M** parameters. Nothing was tested below that.
- Switch-Base with 64 experts reaches the T5-Base step-60k quality at step 450k-equivalent: a "7.5x speedup in terms of step time" at equal FLOPs per token. In wall-clock terms it reaches the same perplexity in "one-seventh the time".
- Against T5-Large, which uses 3.5x more FLOPs per token, Switch-Base still gives a **2.5x** speedup.
- The paper claims the gains hold "using as few as two experts".
- Stability:
  - A pure bfloat16 Switch-Base with 32 experts **diverged** (neg. log perplexity -3.780, against -1.718 in float32).
  - Casting only the router to float32 ("selective precision") fixed it: -1.716, at the same 1,390 examples/s.
  - Shrinking the initialization scale 10x gave an early-training quality of -2.72 ± 0.01, against -3.60 ± 0.68 at the default scale (3 seeds, 32 experts, 3.5k steps).
- Fine-tuning used dropout 0.1, plus "expert dropout" 0.4 inside the experts. GLUE went 84.7 → 85.2. Raising dropout on every layer made results worse.
- Distillation:
  - Distilling the MoE into a dense model keeps about **30%** of the sparse model's quality gain.
  - Switch-Base 3.8B into T5-Base 223M: -1.580 against -1.636 for T5-Base trained from scratch. The teacher reached -1.444.
  - Across teachers from 1.1B to 14.7B, between 37% and 28% of the gain was kept.

### GShard (Lepikhin et al. 2020), https://arxiv.org/abs/2006.16668
- A 600B-parameter top-2 MoE for translation, trained on 2,048 TPU v3 cores for 4 days.
- Introduced the expert capacity limit of O(N/E) tokens, dropping tokens that overflow, plus an auxiliary balancing loss.
- The paper says nothing about small scale. It matters here only as the origin of top-2 routing, capacity and the auxiliary loss.

### ST-MoE (Zoph et al. 2022), https://arxiv.org/abs/2202.08906
- **Router z-loss**, coefficient c_z = **0.001**, stabilized 3 of 3 runs (-1.741 ± 0.02) without hurting quality. Update clipping also stabilized training, but it "significantly hurts the model quality".
- The paper explains why: bfloat16 has about 65,536x larger roundoff error than float32, and the router's exponentials amplify it. Their example: a roundoff of 0.5 on a logit of 128.5 changes a softmax output by 36%.
- **Fine-tuning overfits:**
  - Figure 3 compares ST-MoE-L against dense-L. On SuperGLUE CB (**250** training sequences), the sparse model reaches 100% training accuracy faster but has *lower* held-out accuracy than dense.
  - On ReCoRD (**138k** sequences), sparse beats dense by "several percentage points".
- Fine-tuning only the non-MoE parameters works about as well as fine-tuning everything. Fine-tuning only the MoE parameters, which are about 80% of the parameters, "drastically" degrades quality.
- Sparse models fine-tune best with *smaller batches and a higher learning rate* than dense models. Reusing the dense hyperparameters "can mask any pre-training improvements".
- Expert specialization:
  - **Decoder experts show no meaningful semantic or syntactic specialization** (section 7.2).
  - Encoder experts do specialize, on punctuation, verbs, proper names and similar token classes.
  - So experts do not turn into "plot expert" and "ending expert" modules.

### Clark et al. 2022, "Unified Scaling Laws for Routed Language Models", https://arxiv.org/abs/2202.01169
- Dense base sizes **15M, 25M, 55M, 130M, 370M, 870M and 1.3B**. The 15M base is d=512 with 6 layers; the 25M base is d=512 with 8 layers. These are almost exactly our shape.
- Up to 512 experts, all trained for **130B tokens** on MassiveText.
- "Routing improves the performance of language models across all sizes and variants attempted."
- **The gain shrinks as the dense size grows.** The expert slope b(N) = b + c·log N rises with N, and "All three routing techniques ... predict diminishing improvements from routing when increasing scale".
- N_cutoff, the size beyond which routing stops helping, is **937B** for S-BASE, 85B for RL-R and 83B for HASH, at 130B tokens. "These values are highly dependent on the number of tokens seen."
- Example from the paper: "a model with N = 5M and E = 128 equals the performance of a model with N = 55M and E = 1".
- Recommendations from the paper:
  - "Use routing when training any model with N ⩽ 1.3B".
  - Use S-BASE.
  - Use E ∈ {64, 128}.
  - Use K = 1, with routing on every layer or every other layer.
- **[derived]** I plugged the S-BASE coefficients (Table 3: a = -0.082, b = -0.108, c = 0.009, d = 1.104, E_start = 1.847, E_max = 314.478) into their Eq. 11 at N = 33M. Each row gives the size of dense model the MoE would match ("effective parameter count").

  | Experts | Matches a dense model this many times larger |
  |---:|---:|
  | 2 | 1.24x |
  | 4 | 1.62x |
  | 8 | **2.18x** |
  | 16 | 2.99x |
  | 64 | 5.52x |

  The formula reproduces the paper's own 5M-with-128-experts example: it gives 52M against their 55M.
- The absolute loss changes, for example 0.18 nats at 8 experts, are on MassiveText at a loss of about 3.0. **They will not carry over to our stories, where the loss is about 1.3.** Only the size ratios are a rough guide.

### Krajewski et al. 2024, "Scaling Laws for Fine-Grained MoE", https://arxiv.org/abs/2402.07871
- Covers MoE models from "64x3M" to "64x85M" non-embedding parameters (Tables 3–4), trained on 8–130B tokens on C4. Dense baselines run from 3M to 85M. **This is our scale.**
- Claims "the efficiency gap between dense and MoE models widens as we scale up".
- They argue Clark's shrinking gain came from fixing the token count at 130B: "for short training schedules, they may under-perform dense models".
- Compute-optimal MoE at 1e20 FLOPs matches dense "trained with a 20x greater computing budget", rising to "exceeding 40x" beyond 1e25 FLOPs.
- **The smallest compute-optimal setting in Table 2 is 64x100M, 4.37B tokens, granularity 8, 2.95e18 FLOPs.** Our run is about 5.6e17 FLOPs **[derived: 6 × 33M × 2.835B]**, about 5x below that, so the 20x figure does not apply directly.
- Making every expert the same size as the dense FFN is "not optimal at almost any computational budget". Smaller, more numerous experts win as compute grows.
- Embedding and unembedding parameters are excluded from the FLOP counts.

### Artetxe et al. 2021, "Efficient Large Scale LM with MoE" (Meta, fairseq), https://arxiv.org/abs/2112.10684
- Smallest pair: dense 125M against an MoE with 15B total parameters (512 experts, top-2, MoE on every other layer). 300B tokens.
- At modest budgets, MoE matches dense with "∼4 times less compute", and the gap narrows at scale.
- In-domain, MoE matches dense trained with **8–16x** more compute. Out-of-domain (the Pile) the speedup is only **2–4x**.
- They trained in **pure FP16** on V100s, with 16-bit weights and optimizer state rescaled to avoid underflow. **So fp16 MoE training is feasible.**
- **Fine-tuning MoE was worse:**
  - "it results in worse performance for HellaSwag, PIQA, and Winogrande".
  - StoryCloze, fine-tuned: dense 125M **87.8** against MoE 15B **80.3**. Zero-shot it was the other way round: 66.0 against 73.6.
  - HellaSwag, fine-tuned: dense 125M 50.7 against MoE 15B 37.3.
  - They fine-tuned the MoE exactly like the dense model and did not try MoE-specific settings.

### DeepSeekMoE (Dai et al. 2024), https://arxiv.org/abs/2401.06066
- Validation scale: 9 layers, hidden 1,280, 100B tokens.
- Results at **0.2B active** parameters, Table 1, Pile loss:

  | Model | Total parameters | Pile loss |
  |---|---:|---:|
  | Dense | 0.2B | 2.060 |
  | Hash Layer | 2.0B | 1.932 |
  | Switch | 2.0B | 1.881 |
  | GShard (0.3B active) | 2.0B | 1.867 |
  | DeepSeekMoE (0.3B active) | 2.0B | 1.808 |

- HellaSwag: dense 38.8, Switch 49.1, DeepSeekMoE 54.8.
- DeepSeekMoE splits experts finely (1 shared + 63 routed, 7 active, each a quarter of the FFN size). It matches GShard with 1.5x the expert parameters, and it nearly matches the **Dense×16** upper bound (Pile loss 1.806 against 1.808) at 4.3T against 24.6T FLOPs per 2K tokens.
- These gains need **10x total parameters** (2.0B total against 0.2B dense).

### OLMoE (Muennighoff et al. 2024), https://arxiv.org/abs/2409.02060
- Controlled comparison: 1.3B dense against an MoE with 1.3B active and 6.9B total (64 experts, 8 active, FFN 1,024 against 8,192), 130B tokens.
- The MoE reaches the dense model's quality with **~3x fewer tokens/FLOPs**. In wall-clock time that is only **~2x**, because throughput drops to 23,600 tokens/s per GPU from 37,500 (H100, optimized dropless kernels).
- Shared expert: "sharing an expert performs slightly worse", so OLMoE does not use one.
- Load-balancing loss at 0.01 helps. Without it, "initially all tokens in the first layer are assigned to the 6th expert", and the other experts stay "dead weights".
- Router z-loss at 0.001 improves stability (fewer spikes) and quality.
- Expert-choice routing runs about 20% faster (29,400 tokens/s) but OLMoE keeps token choice.
- Sparse upcycling of OLMo-1B, which had already trained on 2T tokens (heavily overtrained): an MoE from scratch caught up after ~500B tokens and overtook it at ~600B, so upcycling bought "only ... 25%" of the original compute. **Our 33M model at ~85 tokens per parameter is also overtrained, so expect little from upcycling.**
- Fine-tuning: turning the load-balancing loss *off* during SFT was better (54.0 against 52.8 after SFT, 57.7 against 57.1 after DPO). Balance did not get worse during SFT.

### JetMoE-8B (Shen et al. 2024), https://arxiv.org/abs/2404.07413
- 8B total and about 2B active, with experts in both attention and FFN. 1.25T tokens, 30,000 H100 hours, under $0.1M.
- Load-balancing loss 0.01 and z-loss 0.001, following ST-MoE.
- Nothing here at small scale.

### Qwen3 technical report, https://arxiv.org/abs/2505.09388
- Qwen3-30B-A3B: 128 experts, 8 active, **no shared experts**, global-batch load-balancing loss.
- Qwen3 MoE base models match Qwen3 dense base models "with only 1/5 activated parameters".
- **All Qwen3 models at or below 32B (0.6B–32B) are dense. MoE is used only for 30B-A3B and 235B-A22B.**
- The small models are trained by "strong-to-weak distillation" from the large ones.

### Smallest scale with a clear gain
- In active-parameter terms, gains appear at every scale anyone has tested:
  - 15M dense bases in Clark.
  - 3M–85M in Krajewski.
  - About 15M active on TinyStories (section 3).
  - 125M in Artetxe.
- Size of the gain, in compute-equivalent terms:
  - 2–4x out-of-domain and 8–16x in-domain (Artetxe, 125M base, 512 experts).
  - ~3x tokens (OLMoE, 1.3B, 64 experts).
  - About 2.2x effective size with 8 experts at 33M (Clark, **[derived]**).
- **The gain always comes from more *total* parameters.** At equal total parameters, dense matches or beats MoE in every controlled test I found:
  - DeepSeekMoE's Dense×16 upper bound.
  - The TinyStories study in section 3.
  - The Parrots paper in section 2.

---

## 2. Reasoning or only memorization?

### Mixture of Parrots (Jelassi et al., ICLR 2025), https://arxiv.org/abs/2410.19034
- Abstract: as the number of experts grows at fixed active parameters, "memorization performance consistently increases while the reasoning capabilities saturate".
- Theory: some graph reasoning problems "cannot be solved by any number of experts of a certain width", yet a dense model "with a slightly larger width" solves them.
- Synthetic tasks:
  - Shortest path: MoE accuracy does not improve with more experts, while dense accuracy rises with width.
  - Phone-book memorization: MoE matches dense of equal *total* parameters.
- Pretraining: 20 layers, widths 256–4,096 (MoE 256–1,024), 8–64 experts (256 at width 256), top-2 dropless, 63B tokens.
  - World knowledge (TriviaQA, Natural Questions) follows *total* parameters.
  - Commonsense reasoning (HellaSwag, WinoGrande) and math follow *active* parameters. "MoEs perform worse than dense models" at equal total parameters.
  - At fixed validation perplexity, MoE ≈ dense on reasoning and MoE > dense on knowledge.
  - MoE shows "a larger gap between train and test accuracy" than dense at fixed total parameters, so it overfits more.

### Nakamura et al., "Optimal Sparsity of MoE LMs for Reasoning Tasks" (ICLR 2026 oral), https://arxiv.org/abs/2508.18672
- Abstract only. I did not read the size ranges.
- Memorization keeps improving with total parameters, while reasoning saturates or even regresses.
- "models with identical training loss but greater active compute achieve higher reasoning accuracy".
- "reasoning is data-hungry", so it needs an optimal number of tokens per parameter.
- The abstract says neither GRPO nor extra test-time compute closes the reasoning gap for sparser models.

### TinyStories (Eldan & Li 2023), https://arxiv.org/abs/2305.07759, our domain
- "model depth is more important for keeping consistent with the content than for generating syntactically correct language".
- "instruction-following depends more heavily on the number of layers, in comparison with the coherence of the plot for which the hidden dimension is more important".
- **MoE adds neither layers nor residual width.** It adds FFN memory. Our failure modes (plot logic, roles, rule-following) map to depth and width in this source, not to memorized facts.

### Instruction following
- I found no source showing MoE specifically helps instruction following at small scale.
- Artetxe and ST-MoE show MoE fine-tunes *worse* on small supervised sets unless it is regularized.
- **[unverified]** No controlled study of MoE versus dense for story-plan or rule adherence exists that I could find.

---

## 3. Small MoE experiments people have run

### "Dense vs Sparse Pretraining at Tiny Scale" (Wael, arXiv 2605.13769, May 2026), https://arxiv.org/abs/2605.13769
- Single author and not peer reviewed, but the closest match to our setup.
- TinyStories, LLaMA-style model, SentencePiece vocabulary 30,008, 512-token windows, 426.3M training tokens, RTX 3060.
- 4 experts, top-2, dropless, Switch balancing loss and z-loss.
- Results over 3 seeds:

  | Model | Total parameters | Active parameters | Validation loss |
  |---|---:|---:|---:|
  | Dense, matched on active | 14.89M | 14.89M | 1.6545 ± 0.0012 |
  | **MoE** | **21.06M** | **14.77M** | **1.5788 ± 0.0020** |
  | Dense, matched on total | 21.06M | 21.06M | **1.5608 ± 0.0025** |

- So the MoE gains 0.076 against equal active parameters and **loses 0.018 against equal total parameters**. The active-matched advantage grows with tokens, and the total-matched gap narrows.
- Top-1 routing without balancing **collapsed within 100 steps**: "most layers routed nearly all tokens to one expert". Balancing fixed it. Top-2 gave the main gain over top-1 (2.1618 against 2.1981 at 40.5M tokens). Z-loss barely changed the loss (2.1619).
- The author does "not claim a wall-clock sparse-training win".

### nanoMoE (Cameron Wolfe), https://cameronrwolfe.substack.com/p/nano-moe and https://github.com/wolfecameron/nanoMoE
- 6 layers, d = 368, 8 experts, top-2, MoE on every other layer. About 25B tokens of OpenWebText on 2x RTX 3090 over about 5 days.
- Recipe: capacity factor 1.25 for training and 2.0 for evaluation, load-balancing 0.01, z-loss 0.001, bf16 with an fp32 router, init scale 0.1. The post lists the two coefficients the other way round in one place.
- Ablation: the plain baseline diverged. Each fix "delayed the divergence somewhat", and only all fixes together completed training.
- Final loss about 3.35, against GPT-2 124M at 3.12 on OpenWebText. **There is no dense comparison at matched compute.**

### Sijun He nanoGPT-MoE, https://sijunhe.github.io/2025/03/23/nano-moe.html (blog)
- GPT-2 Small base, OpenWebText, about 5B tokens (10k steps at 0.5M tokens per step), 8x V100.

  | Model | Total parameters | Validation loss |
  |---|---:|---:|
  | Dense Small | 124M | 3.151 |
  | 4 experts | 293M | 3.076 |
  | 8 experts | 520M | 3.036 |
  | 16 experts | 973M | 3.021 |
  | Dense Medium | 353M | **2.955** |

- **16 experts with 973M total parameters still lose to a 353M dense model.**
- Without the auxiliary loss, balance drifted to about 1.2, as if 1–2 of 8 experts were dropped, but the LM loss changed by only about 0.01. Auxiliary loss at α = 0.02 gave "almost no spikes".
- The implementation loops over experts and is "not the most efficient".

### CoSMoEs (Meta, Huber et al. 2025), https://arxiv.org/abs/2503.00245
- Llama3 architecture, 8 experts with 2 active, FineWeb-edu. 310k steps × batch 2,048 × length 2,048 ≈ 1.3T tokens **[derived]**.
- "Wearable" size, average over 9 zero-shot tasks:

  | Model | Average |
  |---|---:|
  | Dense 189M | 39.90 |
  | **MoE 188M active / 377M total** | **43.22** |
  | Dense 380M | 42.91 |

  **So 2x total parameters, with 8 experts top-2, matched a 2x dense model at equal total.**
- Phone size: MoE 1.37B/3.75B scores 51.13, against 48.78 for dense 1.5B and 52.80 for dense 3.61B.
- CPU generation speed: MoE 4.30 tokens/s against 4.47 for the FLOP-matched dense model and 1.77 for the parameter-matched dense model (Hugging Face code, no special kernels). Peak memory is the same as the parameter-matched dense model unless experts are offloaded.

### Other small releases
- tlm26 and tinymoe2m are sub-2M TinyStories MoEs on Hugging Face. They are debugging assets with no dense comparison, and I did not read them.

---

## 4. Practical costs for our hardware

### Memory
- All experts must sit in RAM or VRAM. Example: 8 experts at half the FFN width with top-2 keeps active compute equal, which makes each layer's FFN 4x larger.
  - **[derived]** Total ≈ 33M + 10 × 6.2M ≈ **95M** parameters: about 190 MB in fp16, 380 MB in fp32.
  - That fits the demo's 2.7 GB RAM and the T4's 16 GB with Adam (16 bytes per parameter ≈ 1.5 GB).
  - **Memory is not the blocker at our size.**

### Throughput on T4 (sm75, fp16, no bf16)
- `torch.nn.functional.grouped_mm`: "CUDA execution is supported on devices with SM≥80" (https://docs.pytorch.org/docs/main/generated/torch.nn.functional.grouped_mm.html). **The T4 cannot use it.**
- MegaBlocks' README states no GPU requirements; its grouped GEMM path is recommended "for Hopper" (https://github.com/databricks/megablocks). T4 support is **[unverified]**.
- On a T4 we would loop over experts (sort, gather, E small GEMMs, scatter) or use Switch-style fixed-capacity `bmm`.
  - **[estimate, unmeasured]** Expect a 1.3–2x slowdown per token against dense at d = 512. Small GEMMs and gather/scatter dominate, and dynamic shapes defeat `torch.compile`.
  - Even OLMoE with optimized kernels lost 37% of throughput (23.6k against 37.5k tokens/s per GPU).
- **Measure before deciding:** a 200-step timing test.

### fp16 stability
- Switch's bf16 run diverged without an fp32 router. fp16 has a smaller range (maximum 65,504) than bf16, so router logits overflow sooner.
- Artetxe trained MoE in pure FP16 successfully (fairseq).
- Our dense run already skipped 17 updates for fp16 overflow.
- Required: fp32 router, z-loss 0.001, balancing loss 0.01, init scale about 0.1, gradient clipping 1.0 (OLMoE clips at 1.0).

### Load balancing
- Standard values: 0.01 (OLMoE, JetMoE, ST-MoE); nanoGPT blog used 0.02.
- Collapse without balancing at tiny scale happens within 100 steps (Wael), and as dead experts (OLMoE).
- Global-batch balancing is the newer choice (Qwen3).

### Batch size
- Each expert sees k/E of the tokens, so its gradients are noisier.
- ST-MoE fine-tuning favours *smaller* batches and a higher learning rate.
- **[unverified]** I found no small-scale pretraining batch study. Our current batch is large (100k tokens/s), so this is unlikely to bind.

### TPU v5e / JAX
- MaxText supports MoE: Mixtral, DeepSeek, Qwen3-MoE (https://github.com/AI-Hypercomputer/maxtext).
- Dropless paths: Tokamax or JAX ragged dot, or Megablox. Dense matmul can run with a capacity factor (https://maxtext.readthedocs.io/en/latest/reference/core_concepts/moe_configuration.html).
- bf16 is native on TPU, which removes the fp16 concern.
- Porting our trainer to JAX is a large one-off cost. MaxText on v5e for a 4,096-vocabulary custom model is **[unverified]**.

### CPU inference
- llama.cpp has `qwen3moe` and `olmoe` architectures in `src/llama-arch.cpp`. A Qwen3-shaped MoE could in principle export to GGUF. Not tested with our 4,096-token tokenizer.
- CoSMoEs on CPU: MoE generation is about 4% slower than FLOP-matched dense and 2.4x faster than parameter-matched dense.
- Community llama.cpp CPU numbers for Qwen3-30B-A3B (about 17 tokens/s at Q4_K_M with 8 threads) are anecdotal **[unverified quality]**.
- At 33M active parameters our demo is fast anyway, so speed is not the issue.

---

## 5. Fine-tuning and distillation of MoE

- **Overfitting on small supervised sets:**
  - ST-MoE: CB with 250 examples, sparse is worse than dense; ReCoRD with 138k, sparse is better.
  - Artetxe: StoryCloze fine-tuned 80.3 (MoE) against 87.8 (dense 125M); HellaSwag 37.3 against 50.7.
  - Parrots: larger train–test gap.
  - Our supervised set (story requests) is small, so this risk applies.
- **Mitigations from the sources:**
  - Expert dropout 0.4 with dropout 0.1 elsewhere (Switch).
  - Fine-tune only non-MoE parameters (ST-MoE: as good as fine-tuning everything).
  - Smaller batch and higher learning rate (ST-MoE).
  - Drop the load-balancing loss during SFT (OLMoE: 54.0 against 52.8).
- **Distillation:**
  - MoE into dense keeps about 30% of the gain (Switch).
  - Dense teacher into small dense student works well. Gemma 2 (https://arxiv.org/abs/2408.00118), 2B model, 500B tokens: average of 3 benchmarks 60.3 from scratch against **67.7 distilled** from 7B. Validation perplexity at 200M parameters: 23 from scratch against 21 distilled. "the gain remains as the model size is scaled".
- **Sparse upcycling** (Komatsuzaki et al. 2022, https://arxiv.org/abs/2212.05055): beats dense counterparts "using only ~50% of the initial dense pretraining sunk cost" (encoder-decoder, expert choice). OLMoE found the advantage gone after 25% extra compute on an overtrained decoder-only model.

---

## 6. Alternatives at equal compute

- **Deeper and thinner dense** (MobileLLM, Liu et al. 2024, https://arxiv.org/abs/2402.14905):
  - 19 models at about 125M and 350M. "deeper and thinner models outperform their shallower and wider counterparts". "30 or even 42 layers perform significantly better than those with 12 layers" at 125M.
  - The effect is "even more pronounced" on TriviaQA and RACE (reading comprehension).
  - Total gain over the previous state of the art: +2.7% (125M) and +4.3% (350M).
  - Block-wise weight sharing adds +0.7/+0.8% with no size increase. It runs adjacent blocks twice, which gives more depth for free and helps the small-RAM demo.
  - TinyStories ties instruction-following to layers, which points the same way for us.
- **More or better data:**
  - Our run repeated about 0.57B unique tokens five times. More unique tokens help both architectures, and MoE's memorization bias makes repeated data riskier for MoE.
  - Nakamura: reasoning is "data-hungry".
- **Distillation from a strong teacher:**
  - Gemma 2: +7.4 points from distillation at 2B, and lower perplexity at 200M.
  - Qwen3 trains its 0.6B–8B dense models by strong-to-weak distillation.
- **Simply a larger dense model:**
  - At our parameter counts the demo RAM is not binding. A 2x dense model at the same total parameters as an 8-expert MoE equals or beats it on quality: Wael −0.018 for MoE; CoSMoEs about +0.3 points for MoE.
  - The dense model costs 2x training FLOPs.
  - At 33M with a 2.7 GB budget, we can afford the parameters. **What we are short of is GPU hours, not RAM.**

---

## Judgement for our project

1. **Gain size.** Expected gain in validation loss at equal *active* compute is real but modest: −0.05 to −0.08 nats at 4–8 experts on TinyStories-like data (Wael −0.076 with 4 experts top-2; Clark **[derived]** about 2.2x effective size with 8 experts).
2. **Equal total parameters.** At equal total parameters there is no gain: dense is equal or better.
3. **Our failure modes.** Plot logic, roles, endings and rules are reasoning and consistency failures. Parrots, Nakamura and TinyStories all tie these to active compute, depth and width, not to stored-parameter memory. MoE's extra capacity goes mostly to memorization. Expected effect on our 100-request scores: small, likely within reviewer noise **[judgement]**.
4. **Costs on our setup.**
   - No grouped GEMM on T4, so an estimated 1.3–2x slower per token.
   - fp16 router risk and collapse risk need four stabilizers.
   - Overfitting risk in our small supervised stage.
   - A matched full run costs about 16–30 GPU hours, which is a whole week's quota.
5. **Better uses of the same GPU hours:**
   - Distillation from the teacher (data and logits).
   - More unique data instead of five passes.
   - A deeper-thinner dense model (for example 16–20 layers at width 384–448, or MobileLLM-style weight sharing).

**Verdict:** not worth a full from-scratch run now. If we want evidence, the smallest sensible experiment is a matched pilot:

- Copy the existing 2,000-step / 120M-token learning-rate pilot format, one T4 per arm, about 0.3–0.5 GPU hours per arm.
- Arm A: the current dense 33M model.
- Arm B: the same model with every FFN replaced by 8 experts, each half the SwiGLU width (672), top-2. That gives equal active FLOPs and about 95M total parameters. Use an fp32 router, balancing 0.01, z-loss 0.001, init 0.1 and clip 1.0.
- Arm C: a dense deeper-thinner model at about 33M (for example 16 layers at width 416).
- Log tokens/s, validation loss (old data plus TinyStories/SimpleStories), expert-load entropy and dead experts.
- Proceed to request-following scoring only if B beats both A and C by at least 0.03 in validation loss **and** loses at most 30% throughput.
