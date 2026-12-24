# Research notes: a 300M–1B from-scratch story decoder on free compute

Date: 24 December 2026. Research agent output. Intended path was
`/private/tmp/claude-501/s/202886283991/scratchpad/research-1b/arch.md`. Plan mode was switched on mid-task, and it allows writing only this file. The parent agent should copy this file there.

Tags: **[verified]** I read it in the primary source (paper, official config, or repo file). **[secondary]** It comes from a third-party page or a summary. **[estimate]** It is my own calculation or judgement. **[unverified]** It is a plausible claim I did not check.

---

## 1. Reference model configurations

All rows are from the official `config.json` on Hugging Face, unless the row is marked otherwise. Gemma and Llama are gated, so I read them from byte-identical `unsloth/*` mirrors. FFN = SwiGLU intermediate size. "tied" = tied input and output embeddings.

| Model | Layers × width | Heads q/kv (head dim) | FFN | Vocab | Tied | RoPE θ / context | Special | Train tokens |
|---|---|---|---|---|---|---|---|---|
| SmolLM2-360M | 32 × 960 | 15/5 (64) | 2560 | 49,152 | yes | 1e5 / 8k | Llama style | 4T |
| SmolLM2-1.7B | 24 × 2048 | 32/32 (64) | 8192 | 49,152 | yes | 1.3e5 / 8k | MHA | ~11T |
| SmolLM3-3B | 36 × 2048 | 16/4 (128) | 11008 | 128,256 | yes | 5e6 / 64k | NoPE every 4th layer, intra-document mask, no weight decay on embeddings | 11.2T |
| Qwen3-0.6B | 28 × 1024 | 16/8 (128) | 3072 | 151,936 | yes | 1e6 / 32k | QK-norm, no bias | 36T |
| Qwen3-1.7B | 28 × 2048 | 16/8 (128) | 6144 | 151,936 | yes | 1e6 / 32k | QK-norm | 36T |
| Qwen3.5-0.8B | 24 × 1024 | attention 8/2 (256) | 3584 | 248,320 | yes | 1e7, partial rotary 0.25 / 262k | Gated DeltaNet : attention = 3:1, attention output gate, 1 MTP layer | [unverified] |
| Gemma 3 1B | 26 × 1152 | 4/1 (256) | 6912 (GeGLU) | 262,144 | yes [secondary] | 1e6 global, 1e4 local / 32k | sliding window 512, 5 local : 1 global | 2T |
| Llama 3.2 1B | 16 × 2048 | 32/8 (64) | 8192 | 128,256 | yes | 5e5 + llama3 scaling / 128k | pruned from 8B, logit distillation from 8B and 70B | up to 9T |
| OLMo 2 1B | 16 × 2048 | 16/16 (128) | 8192 | 100,352 | no | 5e5 / 4k | QK-norm, norm on sublayer outputs | 4T + 50B mid-training |
| MobileLLM-125M | 30 × 576 | 9/3 | 1536 | 32k | yes | — | deep and thin | 1T |
| MobileLLM-350M | 32 × 960 | 15/5 | 2560 | 32k | yes | — | deep and thin | 1T |
| MobileLLM-R1-950M | 22 × 1536 | 24/6 (64) | 6144 | 128k | yes | — / 2k pretraining | QK-norm | 4.2T |
| MiniCPM4-0.5B | 24 × 1024 | 16/2 (64) | 4096 | 73,448 | — | LongRoPE / 32k | μP-style (`scale_emb` 12, `dim_model_base` 256, `scale_depth` 1.4) | [unverified] |
| Falcon-H1-0.5B | 36 × 1024 | 8/2 (64) | 2048 | 32,784 | no | 1e11 / 16k | attention and Mamba2 in parallel in every layer, μP multipliers | [unverified] |
| Hymba-1.5B | 32 × 1600 | 25/5 | 5504 | — | — | — / 8k | attention and Mamba heads in parallel, only 3 global-attention layers, 128 meta tokens | [unverified] |
| OLMoE-1B-7B | 16 × 2048 | 16/16 | 1024 per expert | 50,304 | no | 1e4 / 4k | 64 experts, top-8, 1.3B active of 6.9B | 5.1T |

Sources:
- SmolLM2-360M config: https://huggingface.co/HuggingFaceTB/SmolLM2-360M/raw/main/config.json [verified]
- SmolLM2-1.7B config: https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/raw/main/config.json [verified]
- SmolLM2 tokens: https://arxiv.org/html/2502.02737v1 [verified]
- SmolLM3 config: https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base/raw/main/config.json [verified]. Recipe: https://huggingface.co/blog/smollm3 [verified]
- Qwen3 configs: https://huggingface.co/Qwen/Qwen3-0.6B-Base/raw/main/config.json and the matching 1.7B file [verified]
- Qwen3 card ("36 trillion tokens", "qk layernorm for all models"): https://huggingface.co/Qwen/Qwen3-0.6B-Base [verified]
- Qwen3.5-0.8B config: https://huggingface.co/Qwen/Qwen3.5-0.8B/raw/main/config.json [verified]
- Gemma 3 1B config: https://huggingface.co/unsloth/gemma-3-1b-pt/raw/main/config.json [verified]. The card says "1B with 2 trillion tokens" [verified].
- Llama 3.2 config: https://huggingface.co/unsloth/Llama-3.2-1B/raw/main/config.json [verified]. Model card: https://raw.githubusercontent.com/meta-llama/llama-models/main/models/llama3_2/MODEL_CARD.md ("up to 9 trillion tokens"; logits from 8B and 70B used "as token-level targets") [verified]
- OLMo 2 1B config and card: https://huggingface.co/allenai/OLMo-2-0425-1B [verified]
- MobileLLM configs (Table 9): https://arxiv.org/html/2402.14905v2 [verified]
- MobileLLM-R1 (Table 3 and Table 4): https://arxiv.org/html/2509.24945v3 [verified]
- MiniCPM4, Falcon-H1, Hymba and OLMoE configs are on Hugging Face under `openbmb/MiniCPM4-0.5B`, `tiiuae/Falcon-H1-0.5B-Base`, `nvidia/Hymba-1.5B-Base` and `allenai/OLMoE-1B-7B-0125` [verified]

**Gemma 4.** It has no dense 1B model. The small models are E2B (5.1B total, 2.3B effective) and E4B, released on 2 April 2026, and both share KV caches across layers. https://sebastianraschka.com/llm-architecture-gallery/models/gemma-4-e2b/ [secondary]. https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/ [secondary]

**Compute context.** OLMo 2 1B used 0.35e23 FLOPs, and SmolLM2 1.7B used 1.1e23 FLOPs (OLMo card table [verified]). Our budget is about 1e20 FLOPs, or roughly 0.3% of OLMo 2 1B [estimate]. This model will not have broad world knowledge, so it has to win on its narrow domain.

---

## 2. What matters at this scale, and what is fashion

### Choices that matter (evidence)

- **Data quality and mix come first.**
  - SmolLM2 is a data-centric paper. Its English web ablations used 1.7B models trained on 350B tokens each. https://arxiv.org/html/2502.02737v1 [verified]
  - In MobileLLM-R1's ablations, removing FineWeb-Edu caused the largest drop across domains. https://arxiv.org/html/2509.24945v3 [verified]
- **Depth beats width below 1B.** At the 125M class, 30 layers × 512 averaged 44.8 and 12 layers × 768 averaged 43.9. https://arxiv.org/html/2402.14905v2 [verified]
- **SwiGLU helps.** It gave +1.3 points at 125M (42.6 to 43.9). Same source [verified].
- **GQA is neutral to positive.**
  - MobileLLM: +0.4 points at 125M and +0.7 at 350M [verified].
  - SmolLM3: GQA "matched" MHA in 3B ablations on 100B tokens [verified].
- **Tied embeddings help small models.** They cost −0.2 points but save 11.8% of parameters, and spending the saved parameters on two extra layers more than recovers the loss (44.6 to 45.0). MobileLLM [verified]. Every reference model of 1B or smaller except OLMo 2 and Falcon-H1 ties its embeddings.
- **Stability measures are cheap insurance.** OLMo 2 ablations: https://arxiv.org/html/2501.00656v2 [verified]
  - **Init:** N(0, 0.02) for all weights cut the gradient spike score from 0.40 to 0.03.
  - **Embeddings:** removing weight decay on embeddings moved the score from 0.16 to 0.092.
  - **Norms:** QK-norm plus norm on sublayer outputs moved it from 0.108 to 0.069.
  - **AdamW ε:** 1e-8 instead of 1e-5.
  - **Clipping:** gradient clip 1.0.
  - **z-loss:** about 1e-4 to 1e-5.
  - **Throughput cost:** QK-norm cost "almost 10%" throughput in OLMoE on H100. https://arxiv.org/html/2409.02060v2 [verified]
- **Intra-document masking** helped speed and stability in SmolLM3 ablations [verified]. It matters when short stories are packed into 2048-token rows.
- **A tuned LR and batch, plus a WSD schedule.** See section 3.

### Fashion for our case (skip or defer)

- **MoE.** See section 4.
- **Multi-token prediction (MTP).** At 0.3B it was worse than the baseline (MBPP 1.8 vs 1.7 vs 1.0), and it was mixed at 0.6B. On natural-language tasks, n=2 equalled the baseline and n=4 "regresses a bit". https://arxiv.org/html/2404.19737v1 [verified]
- **NoPE layers.** SmolLM3 found they help long context only [verified]. Our context is at most 2k.
- **Hybrid linear attention** (Gated DeltaNet in Qwen3.5, Mamba in Falcon-H1 and Hymba). The gains are in long context and inference memory. At context ≤2048 there is no expected quality gain [estimate], and it adds kernel risk on TPU.
- **Huge vocabularies** (128k–262k). At width 1024–1536, the embedding table would take 15–30% of the parameters [estimate]. A 32k BPE trained on our own mix is enough.
- **Layer sharing** (MobileLLM-LS). It added +0.7 points at 125M on 1T tokens [verified], but it doubles the compute per parameter. We are compute-bound, not memory-bound.
- **Gated attention output** (a head-wise sigmoid gate after SDPA, used by Qwen3.5). It is reported to improve stability and to "tolerate larger learning rates", tested on 1.7B dense models with 3.5T tokens. https://arxiv.org/abs/2505.06708 [verified, abstract]. It is a cheap optional ablation. Do not adopt it without a proxy test.

---

## 3. Training recipe

### Optimizer

- **AdamW** is the safe default: β = (0.9, 0.95), ε = 1e-8, weight decay 0.1, clip 1.0. SmolLM2, SmolLM3, MobileLLM-R1 and OLMo 2 all use it [verified].
- **Muon (Moonlight).** https://arxiv.org/html/2502.16982v1 [verified]
  - Update: `W ← W − η(0.2·O·√max(A,B) + λW)`. The 0.2·√max factor matches the update RMS of AdamW, so AdamW learning rates and weight decay carry over.
  - Newton–Schulz: 5 steps with (a, b, c) = (3.4445, −4.7750, 2.0315). Nesterov momentum 0.95. Weight decay 0.1.
  - AdamW still handles the embeddings, the LM head and the RMSNorm gains.
  - Claim: "about 52% training FLOPs" of AdamW at the compute-optimal point.
  - Caveat: optimizers should not be mixed between pretraining and fine-tuning. A Muon-pretrained model fine-tuned with AdamW scored worse (GSM8K 62.1 vs 68.0).
- **Independent check.** https://arxiv.org/abs/2509.02046 (Fantastic Pretraining Optimizers) [verified]
  - Matrix optimizers (Muon, Soap) give a "1.4x over AdamW for 0.1B" models, falling to "merely 1.1x for 1.2B" models.
  - The models were 0.1B–1.2B, trained at 1–8× the Chinchilla token count.
  - Lesson: at about 0.5B, expect about 1.15–1.25× [estimate], and only with per-optimizer tuning.
- **MuonClip (Kimi K2).** It adds QK-clip to Muon against attention-logit blow-up at 1T scale. https://arxiv.org/abs/2507.20534 [verified, abstract]. It is not needed at our scale if we use QK-norm [estimate].
- **Verdict.** Run the AdamW baseline first. A/B Muon on the 125M proxy, and adopt it only if it reaches the same loss with ≥15% fewer tokens. If Muon is adopted, fine-tune with Muon as well. MaxText has built-in Muon (`opt_type: muon`, `muon_consistent_rms` with 0.2 recommended). https://raw.githubusercontent.com/AI-Hypercomputer/maxtext/main/src/maxtext/configs/base.yml [verified]

### Finding the LR and batch size cheaply

- **Step Law (StepFun).** https://arxiv.org/html/2503.04715v4 [verified]
  - η = 1.79·N^−0.713·D^0.307, where N = non-embedding parameters and D = tokens.
  - B_tokens = 0.58·D^0.571.
  - Fitted on 60M–1B models and 2B–100B tokens, with AdamW (0.9, 0.95), weight decay 0.1, clip 1, 2000 warmup steps, cosine decay to 1e-5, and sequence length 2048.
  - Loss is convex in LR and B, with a flat plateau near the optimum.
- **DeepSeek LLM.** https://arxiv.org/html/2401.02954v1 [verified]
  - η = 0.3118·C^−0.125 and B = 0.2920·C^0.3271, where C = M·D and M = non-embedding FLOPs per token.
  - Fitted on 1e17–2e19 FLOPs. Near-optimal settings form a "wide" band.
- **Predictions for our sizes** [estimate, my arithmetic from the formulas above]:

| Model | Tokens | Step Law η | Step Law batch | DeepSeek η | DeepSeek batch |
|---|---|---|---|---|---|
| 50M proxy (38M non-embedding) | 1B | 4.5e-3 | 80k | 2.2e-3 | 133k |
| 125M proxy | 2B | 2.9e-3 | 120k | 1.8e-3 | 230k |
| 300M (290M non-embedding) | 10B | 2.1e-3 | 0.30M | 1.2e-3 | 0.55M |
| 500M (495M non-embedding) | 20B | 1.7e-3 | 0.44M | 1.05e-3 | 0.86M |
| 500M | 40B | 2.0e-3 | 0.66M | 0.97e-3 | 1.07M |
| 1B (956M non-embedding) | 20–30B | 1.0–1.2e-3 | 0.44–0.56M | 0.92–0.97e-3 | 1.1–1.2M |

  Sanity checks from published runs:
  - SmolLM2-360M used peak 3e-3 [verified].
  - SmolLM2-1.7B used 5e-4 [verified].
  - MobileLLM-R1 used 4e-3 [verified].
- **Smaller batches.** Small batches are equal or better per FLOP when β2 is scaled with batch size, keeping its half-life fixed in tokens: β2* = β2^(B*/B). Tested up to 1.3B. https://arxiv.org/html/2507.07101v2 [verified]. Do not inflate the batch for throughput beyond about 0.5–1M tokens.
- **μP family.**
  - CompleteP claims "12-34%" compute savings and transfer across depth. https://arxiv.org/abs/2505.01618 [verified, abstract]
  - u-μP: standard μP "does not give effective transfer for Llama-style models", and u-μP fixes this. With u-μP, sweeping only the LR is near-optimal. https://arxiv.org/html/2407.17465v3 [secondary, search summary]
  - Cerebras workflow: tune on a 40M proxy, then transfer to 111M–2.7B. https://cerebras.ai/blog/the-practitioners-guide-to-the-maximal-update-parameterization [secondary]
  - Verdict: μP is worth it only if the framework supports it natively. MaxText does not ship it as a switch [unverified]. With standard parameterization plus a Step Law prior and a 3-point LR check at the target size, we get most of the value at no implementation risk [estimate].

### Schedule

- **WSD** (warmup, then stable, then decay).
  - SmolLM2-1.7B and SmolLM3: 2000 warmup steps, then linear decay to 0 over the last 10% [verified].
  - SmolLM2-360M: 20% decay [verified].
  - Hägele et al.: the gain from cooldown length "plateau[s] at around 20%". A 1−sqrt shape beats linear, and constant LR plus cooldown matches cosine. Tested from 33M–360M up to 1B on 460B tokens. https://arxiv.org/html/2405.18392v3 [verified]
  - Benefit for us: we can branch decays from one stable run at several token counts, which suits 9-hour sessions and an unknown final budget.
- **Data repetition.** "Up to 4 epochs of repeated data yields negligible changes to loss". https://arxiv.org/abs/2305.16264 [verified]

### Precision and other choices

- **Precision.** bf16 compute with fp32 master weights. MaxText defaults: `dtype: bfloat16`, `weight_dtype: float32` [verified].
  - T4 lacks bf16, so fp16 needs loss scaling.
  - Fine-tuning a bf16-pretrained 500M model in fp16 on T4 risks overflow above 65,504 [estimate]. Prefer fine-tuning on TPU, or test this first.
- **Sequence length.** Use 2048 with packing and an intra-document mask. Requests plus stories of up to 600 words are under about 1000 tokens [estimate], and 2048 serves the general-text part of the mix.
  - MaxText has `packing: true` [verified]. Segment-aware masking with flash attention is [unverified]; test it in the rehearsal.
- **z-loss.** 1e-4. MaxText setting: `z_loss_multiplier` [verified].
- **MTP.** No (see section 2).
- **Distillation (no ready-made weights).**
  - Llama 3.2 1B and Gemma 3 1B used teacher logits during pretraining [verified for Llama].
  - We can only afford *data* distillation, meaning synthetic stories from free LLMs [estimate].
  - Logit distillation would mean running a teacher on our scarce TPU hours. Ask Sumit, because it is "learning from a ready-made model".

### What a careful team does before the main run

- **Ablation ladder.**
  - SmolLM2 ran data ablations at full size on short budgets [verified].
  - MobileLLM ran its architecture ablations on 0.25T tokens and the final models on 1T [verified].
  - DataDecide: ranking data choices with 150M models picks the winner at 1B in "~80%" of cases. Continuous likelihood metrics (answer log-probabilities) are the most predictive proxies. https://arxiv.org/abs/2504.11393 [verified]
- **Our ladder** [estimate]:
  1. **Throughput rehearsal on TPU (about 1 hour).** Run the 500M config with synthetic data, measure MFU, compile time and checkpoint save/restore, and run a kill-and-resume test.
  2. **Proxy sweeps on 2×T4 and TPU.**
     - 50M × 1B tokens: about 2.8 hours on 2×T4 at our measured 98k tokens/s, or about 8 minutes on TPU.
     - Sweep LR over {0.5, 1, 2} × the Step Law value, for AdamW and for Muon.
  3. **Data mix ablations** at 125M × 2.5B tokens (about 0.7 TPU-hours each at 40% MFU). Compare 3–4 mixes on held-out story loss, a cloze test, and a 20-request generation check.
  4. **Target-size LR check.** Three LRs at 500M, each for about 1B tokens (about 1.5 TPU-hours each). Pick the lowest loss, and confirm there are no spikes.
  5. **Main run**, with WSD and a checkpoint every hour.

---

## 4. Mixture of Experts at small scale

- **OLMoE** (64 experts, top-8, 1.3B active of 6.9B total). https://arxiv.org/html/2409.02060v2 [verified]
  - Against dense at equal active parameters on 130B tokens, it matched dense quality with about 3× fewer tokens. But wall-clock speedup was only about 2× ("23,600 tokens per second per GPU for the MoE vs. 37,500 for dense").
  - Settings: load-balancing loss 0.01, router z-loss 0.001 (about −2% throughput), dropless token-choice routing.
  - A shared expert was "slightly worse". Going from 8 to 32 experts gave about 10% on HellaSwag and MMLU; going to 64 gave only 1–2% more.
- **Joint MoE scaling laws**: MoE can be more memory-efficient than dense at equal loss and training budget, and the best expert count, which can be E=1 (dense), depends on the memory and compute limits. https://arxiv.org/html/2502.05172v1 [secondary, search summary]
- **Memory on v5e-8** (128 GiB HBM, about 126 GiB usable) [estimate]:
  - AdamW with fp32 master weights needs about 16 bytes per parameter.
  - OLMoE-size (6.9B total) would need about 110 GB for weights and optimizer state alone. That does not fit once activations are added.
  - About 2–3B total with 300–500M active fits.
- **Fine-tuning and serving** [estimate / unverified]:
  - MoEs are reported to overfit or be less stable when fine-tuned on small data (ST-MoE, https://arxiv.org/abs/2202.08906) [unverified].
  - Serving on a free CPU needs all experts in RAM.
  - Small expert matmuls lower MXU efficiency on TPU.
- **Verdict.** No MoE in the main run. A pilot is possible later (it needs Sumit's approval): about 8 experts top-2, about 400M active and 1.5B total, compared against the dense 500M model at equal FLOPs on the 125M-proxy ladder first.

---

## 5. Thinking and planning in small models

- **MobileLLM-R1-950M** matches Qwen3-0.6B on reasoning benchmarks, scoring 15.5 on AIME. That needed 4.2T tokens, distillation from Llama-3.1-8B in mid-training, and a 32k-context reasoning fine-tune. https://arxiv.org/html/2509.24945v3 [verified]. These gains are in maths and code, not story writing.
- **SmolLM3 thinking mode** (3B). It used `/think` and `/no_think` flags, 35B tokens of reasoning mid-training (4 epochs, about 140B tokens), and fine-tuning data generated with Qwen3-32B. https://huggingface.co/blog/smollm3 [verified]
- **Learnability gap.** Models of 3B or smaller "do not consistently benefit from long chain-of-thought". Short chains, or a mix of long and short, work better. https://arxiv.org/abs/2502.12143 [verified, abstract]
- **Plan-then-write for stories.**
  - Plan-and-Write (AAAI 2019) used a storyline of keywords before the story and got more coherent, on-topic stories even with small non-LLM models. https://arxiv.org/abs/1811.05701 [secondary, search summary]
  - DOC reported +22.5% absolute plot coherence over Re3, but for large LLMs. https://arxiv.org/html/2212.10077v3 [secondary]
  - I found no 2024–2025 study of plan-then-write at 0.5–2B.
- **Verdict** [estimate]:
  - **Yes:** a *short* plan of 20–50 tokens (characters, setting, 3–5 beats, the requested constraints), emitted before the story as a fine-tuning format, kept as a separate arm (we already have story and plan arms).
  - **No:** long chain-of-thought "thinking mode". It has no evidence for story quality below 3B, and it costs context and fine-tuning data.

---

## 6. Free compute facts

### Kaggle TPU

- **Chip and topology.** TPU v5e-8: 8 chips in a 2×4 topology on one host. Kaggle shows it as "TPU VM v5e-8", and JAX reports "TPU v5 lite" with `jax.device_count()` == 8.
  - https://dev.to/googleai/tpu-mythbusting-cost-and-usage-50ch [secondary, Google DevRel author]
  - https://gabrubuilds.com/guides/kaggle-free-tpu/ [secondary]
  - Our own job metadata says TpuV5E8.
- **Per chip (Google Cloud docs).** 16 GiB HBM, of which about 15.75 usable. 819 GB/s HBM bandwidth. **197 bf16 TFLOPS**, so **1,576 TFLOPS per v5e-8**. ICI 400 GB/s. https://docs.cloud.google.com/tpu/docs/v5e [verified]
  - The Cloud 8-chip VM has 224 vCPU and 384 GB RAM. Kaggle's host RAM is not published [unverified]; run `free -h` in a session.
- **Quota and sessions.**
  - About **20 TPU-hours per week**, a **9-hour session cap**, and only **one TPU session at a time**.
  - Phone verification is required, and you may queue at busy times.
  - An idle session can burn quota for up to 60 minutes.
  - Sources: gabrubuilds and https://github.com/Kitkitkittt/kaggle-tpu-lab [secondary]. A first-hand account ("only get 20 hours/week", queues of "50-60 person line") is at https://chloechiaw.github.io/two-weeks [secondary].
  - The dev.to post says "20 hours per month with a 9-hour daily limit". That conflicts with the weekly figure, which is also what we observe [secondary].
- **Disk and internet.**
  - `/kaggle/working` is limited to 20 GB, and everything else is wiped at session end.
  - Internet must be switched on in Settings.
  - Sources: gabrubuilds [secondary]; https://packtpub.com/en-bg/product/the-kaggle-book-9781801817479/chapter/working-and-learning-with-kaggle-notebooks-4/section/getting-the-most-out-of-notebooks-ch04lvl1sec17 [secondary, 2022].
- **Resuming across sessions** [estimate]:
  - Save an Orbax checkpoint into `/kaggle/working`. For 500M: fp32 weights 2.1 GB plus Adam moments 4.3 GB, about 6.4 GB. For 1B: about 12 GB.
  - Attach that notebook's output as an input to the next session. Alternatively, upload to a private Kaggle dataset through the API, with the credentials kept in Kaggle Secrets.
  - Keep only one checkpoint at a time under the 20 GB cap.
  - Make the data loader position part of the checkpoint so resume is exact.

### Kaggle GPU and other free tiers

- **Kaggle GPU.** 2×T4, about 30 hours per week, 12-hour sessions [secondary]. https://fastero.com/blog/kaggle-gpu
  - T4 peaks at 65 fp16 TFLOPS each [unverified, NVIDIA spec].
  - Our measured 19 TFLOPS on 2×T4 is about 15% MFU.
- **Colab.**
  - The free tier has "dynamic usage limits" and "basic GPU access".
  - Colab offers v5e-1, and now v6e-1 with 32 GB, but free-tier eligibility for TPU is unclear.
  - Sources: https://research.google.com/colaboratory/faq.html and https://developers.google.com/colab/release-notes [secondary]
  - It is useful only as a T4 fallback.
- **TPU Research Cloud (TRC).** https://sites.research.google/trc/faq/ [verified]
  - Free Cloud TPU quota "on a temporary basis", granted to applicants on a rolling basis.
  - "Other GCP services are not free": you pay for a small VM (n1-standard-2) and GCS storage, which the FAQ calls "generally minimal".
  - A GCP project with billing is implied. The project rules forbid paid infrastructure, so this **needs Sumit's decision**.
  - You are expected to share the research publicly.
- **Not checked**: Lightning AI, SageMaker Studio Lab, Hugging Face grants. Their limits are unverified.

---

## 7. Frameworks for TPU

- **MaxText (JAX)** is the recommended framework. https://github.com/AI-Hypercomputer/maxtext [verified]
  - It is the `maxtext` package on PyPI, recommends Python 3.12, and has a built-in `qwen3-0.6b` config: decoder_block "qwen3", `use_qk_norm: true`, `logits_via_embedding: true` (tied embeddings). A custom config means changing `base_emb_dim`, `base_num_decoder_layers`, heads and `base_mlp_dim`.
  - `base.yml` contains: `dataset_type: synthetic`, `packing: true`, WSD (`wsd_decay_steps_fraction`, `wsd_decay_style` linear or cosine), `opt_type` adamw or muon, `z_loss_multiplier`, `mtp_num_layers`, `remat_policy`, `async_checkpointing`, and `gradient_clipping_threshold: 1.0`. https://raw.githubusercontent.com/AI-Hypercomputer/maxtext/main/src/maxtext/configs/base.yml [verified]
  - **v5e MFU** (synthetic data, flash attention, sequence 2048): 16B at **61.1%**, 32B at 66.9%, 64B at 59.9% on 1× v5e-256. https://raw.githubusercontent.com/AI-Hypercomputer/maxtext/main/src/maxtext/configs/tpu/v5e/README.md [verified]
  - There is no published v5e-8 number for 0.5–1B. Expect lower MFU, because the matmuls are smaller: about **35–50%** [estimate]. Measure it in the rehearsal.
- **PyTorch/XLA is deprecated.** "The PyTorch/XLA repo will be archived on November 15, 2026". https://github.com/pytorch/xla README [verified]
  - The GitHub API still showed it as not archived on 24 December 2026, with the last push on 20 October 2026 [verified].
- **TorchTPU** (Google with Meta) is the replacement. https://pytorch.org/blog/introducing-torchtpu/ (20–21 October 2026) [verified]
  - `pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu`. PyPI version 0.3.0, Python ≥3.11.
  - Supports **v5e**, v5p, v6e and v7, eager plus `torch.compile`, DDP, and SimpleFSDP. FSDPv2 is marked "low perf".
  - Its migration claim is `.to("cuda")` → `.to("tpu")`.
  - Feature table: https://raw.githubusercontent.com/google-pytorch/torch_tpu/main/docs/feature_set.md [verified]
  - It is young, and there are no published small-model v5e numbers. It is attractive because our trainer is PyTorch DDP.
  - Plan: benchmark it for 30 minutes against MaxText in the rehearsal. Do not bet the main run on it unprompted [estimate].
- **torchax** is to be deprecated once TorchTPU ships. https://inferencex.semianalysis.com/glossary/torchax [secondary]
- **Levanter** merged into the Marin monorepo in November 2025. It is bitwise deterministic across preemption on TPU. https://github.com/marin-community/levanter [secondary, search snippet]
- **EasyDeL and nanodo** were not checked [unverified].

---

## 8. Feasibility

FLOPs = 6·N·D, plus 10–15% for causal attention at 2048. Peak: v5e-8 = 1,576 TFLOPS. 2×T4 at our measured about 20 TFLOPS effective. [estimate]

| Run | FLOPs | v5e-8 at 30% MFU | at 40% | at 50% | 2×T4 |
|---|---|---|---|---|---|
| 300M × 10B | 2.1e19 | 12 h | 9 h | 7 h | 288 h |
| 500M × 20B | 7.4e19 | 43 h | 32 h | 26 h | 1,020 h |
| 500M × 40B | 1.5e20 | 86 h | 65 h | 52 h | 2,040 h |
| 1B × 20B | 1.3e20 | 78 h | 58 h | 47 h | 1,830 h |
| 1B × 30B | 2.0e20 | 116 h | 87 h | 70 h | 2,750 h |

**Budget** [estimate]:
- 20 TPU-hours per week gives 60 h over 3 weeks or 120 h over 6 weeks, gross.
- Subtract about 15 h for the rehearsal and ablations, and about 10% for queues, compile and checkpoint overhead.
- That leaves about 40 h (3 weeks) or about 95 h (6 weeks) for the main run.
- 30 T4-hours per week is about 2e18 FLOPs, roughly 1.3 TPU-hours. **T4 is for proxies, fine-tuning and evaluation, not for pretraining.**

**Achievable:**
- **3 weeks:** 500M × 15–20B, or 300M × 30B.
- **6 weeks:** 1B × 20–25B (needs ≥40% MFU and no lost sessions), or **500M × 35–45B**.

**Compute-optimal size** [estimate]. At C ≈ 1.3e20, Chinchilla gives N ≈ √(C/120) ≈ 1.0B at 21B tokens. So 1B × 20B is compute-optimal for 6 weeks. 500M × 40B costs the same, should land close in loss because the isoFLOP curve is flat near its optimum [secondary, Chinchilla], and runs 2× faster on CPU at inference.

**Overtraining evidence** [verified]:
- SmolLM2-360M was trained on 4T tokens, about 11,000 tokens per parameter.
- SmolLM2-1.7B used about 6,500 tokens per parameter.
- MobileLLM-R1 used about 4,400 tokens per parameter.
- These teams overtrain on purpose, because quality keeps rising and inference gets cheaper.

**Data.** 20–40B tokens needs a general-text backbone (FineWeb-Edu style) plus stories. Story data can be repeated up to 4 epochs [verified, see section 3].

---

## 9. Evaluation during pretraining

- **Track every N steps:**
  - Held-out loss on (a) our story validation set and (b) a general web validation set. These are the cheapest and most sensitive measures.
- **Cheap downstream tasks** with lm-eval-harness, zero-shot, using *log-probability of the correct answer* scores as recommended by DataDecide [verified]:
  - LAMBADA (narrative cloze, the most story-relevant), HellaSwag, ARC-Easy, PIQA, Winogrande.
- **Reference levels:**
  - SmolLM2-360M: HellaSwag 54.5, ARC (avg) 53.0, PIQA 71.7, Winogrande 52.5. https://huggingface.co/HuggingFaceTB/SmolLM2-360M [verified]
  - With 1/1000th of the tokens, expect clearly lower scores [estimate].
- **Story-specific checks:**
  - A fixed panel of 20–60 development requests, with automatic checks for word count, completeness and keyword adherence.
  - Our blind review for milestones. TinyStories-style rubric grading (grammar, creativity, consistency, plot) [secondary].
  - BabyLM-style BLiMP for grammar [unverified].
  - TinyStories evidence that small models can write stories: models "below 10 million total parameters" produce fluent, consistent stories. https://arxiv.org/abs/2305.07759 [verified]
- **How to compare ablations:**
  - Change one thing at a time, with the same data order and token count.
  - Compare at the end of a *short decay*, not mid-stable-phase, because WSD loss during the stable phase is misleading [estimate].
  - Use 150M-scale rankings, which predict the 1B outcome about 80% of the time [verified].

---

## 10. Recommended configurations [estimate]

Both are Qwen3 or MobileLLM-style decoders: pre-RMSNorm (ε 1e-6) plus QK-norm, RoPE θ = 1e5, SwiGLU, no biases, tied embeddings with no weight decay on them, init N(0, 0.02), 32,768-token BPE trained on our own mix, context 2048 with packing and an intra-document mask, z-loss 1e-4. All dimensions are multiples of 128 for the TPU MXU.

| | **500M (primary)** | **1B (stretch)** | 50M / 125M proxies |
|---|---|---|---|
| Layers × width | 28 × 1280 | 32 × 1536 | 12 × 512 / 16 × 768 |
| Heads q/kv, head dim | 10/2, 128 | 12/4, 128 | 4/2 and 6/2, 128 |
| FFN (SwiGLU) | 3584 | 5120 | 1536 / 2048 |
| Non-embedding / total parameters | 495M / 537M | 956M / 1.007B | 38M / 55M and 101M / 126M |
| Tokens | 20B (3 weeks) to 40B (6 weeks) | 20–25B | 1B / 2.5B |
| Peak LR (AdamW) | about 1.5e-3, search {1e-3, 1.5e-3, 2e-3} | about 1e-3, search {7e-4, 1e-3, 1.4e-3} | sweep 0.5–2× Step Law |
| Batch | about 0.5M tokens (256 × 2048) | about 0.5–1M tokens | 64–128k tokens |
| Schedule | WSD: 1% warmup (≥1000 steps), decay over the last 15–20% with 1−sqrt (or linear) to 0 | same | same |
| Optimizer | AdamW (0.9, 0.95), ε 1e-8, weight decay 0.1, clip 1.0. Muon only if it wins on the proxy | same | AdamW vs Muon A/B |
| Precision | bf16 compute, fp32 master weights | same | fp16 on T4 / bf16 on TPU |
| Checkpoint | about 6.4 GB with optimizer state | about 12 GB | small |

---

## 11. LR and batch search procedure [estimate, grounded in Step Law, DeepSeek and DataDecide]

1. **Prior.** Compute η and B from Step Law for (N_nonembedding, D). Cross-check with DeepSeek. Our numbers are in section 3.
2. **Proxy sweep.** At 50M × 1B and 125M × 2.5B, run η ∈ {0.5, 0.7, 1, 1.4, 2} × prior at a fixed batch. Use WSD with a 20% decay so each run's final loss counts.
   - For the batch, try {0.5×, 1×, 2×} at the best η, scaling β2 to keep its token half-life fixed.
   - This takes about 10 runs: T4 for 50M and TPU for 125M.
3. **Fit.** Fit η_opt(N) across the two proxies as a power law in N. Check the exponent against Step Law's −0.713. If they agree within ±30%, trust the Step Law value at the target size.
4. **Target check.** At the target size, run 3 values of η (0.7×, 1×, 1.4×) for about 1B tokens each with a short decay. Pick the lowest. Reject any value that spikes.
5. **Main run.** Use WSD with hourly checkpoints. Branch a cooldown at about 50% of the budget as an early release candidate, and keep stable-phase checkpoints so training can continue if more quota arrives.

---

## 12. Open items for the primary agent and Sumit

- **Measure** MFU on Kaggle v5e-8 with MaxText for the 500M config. Use synthetic data first, then real data. Also time a 6 GB checkpoint save and restore inside one session.
- **Decide** on TRC. It needs a GCP billing account and small storage and VM costs, which conflicts with the "no paid infrastructure" rule. Sumit must decide.
- **Decide** whether logit distillation from an open teacher counts as "from scratch". Sumit must decide.
- **Fine-tuning precision.** Fine-tuning a bf16-pretrained model in fp16 on T4 needs an overflow test, or the fine-tune should move to TPU.
- **Approvals.** A 90M run, any MoE pilot and any TPU branch all need Sumit's approval under the project rules.
