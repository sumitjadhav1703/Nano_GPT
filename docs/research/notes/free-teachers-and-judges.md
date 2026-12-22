# Stronger teachers, judges and cleaner data for a small story model

Research notes, 22 December 2026. Every number links to the page it came from. Tags: **[verified]** read on the primary page today; **[secondary]** from a third-party page; **[unverified]** could not confirm; **[estimate]** my own arithmetic. A "task" below means one request of about 900 tokens in total (assume 300 in, 600 out).

The model landscape has moved since Qwen3 (April 2025). Several newer open models matter here: Gemma 4 (April 2026, Apache-2.0), Qwen3.8-27B (August 2026, Apache-2.0), GLM-5.3, Nemotron 3 Ultra, Qwen4-35B-A3B (December 2026). They are included where they change a decision.

---

## 1. Free API tiers: teachers and judges

### 1.1 Limits and tasks per day

| Provider | Free models that matter | Free limits | 900-token tasks per day |
|---|---|---|---|
| **Groq** (free plan) | `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b` | Each: 10 RPM, **100 RPD**, 8K TPM, 200K TPD. The page labels the table "Developer plan", but the page source names these rows `freeRows` ([rate limits](https://console.groq.com/docs/rate-limits)) **[verified]** | min(100, 200K/900 = 222) = **100 per model, about 300 across the three** **[estimate]** |
| Groq: older models | Llama-3.3-70B is now "Enterprise / Contact Sales". Qwen3-32B and Kimi-K2 are not in the production or preview lists ([models](https://console.groq.com/docs/models)) **[verified]** | – | 0 |
| **Cerebras** | Catalog now has only `gpt-oss-120b`, `qwen-3.8-27b`, `inkling-2-small`. **No Qwen3-235B or Qwen3-32B** ([models](https://inference-docs.cerebras.ai/models/overview)) **[verified]** | No standing free tier. A one-time **$5 credit, only after adding a payment method, expires in 30 days** ([pricing](https://www.cerebras.ai/pricing)) **[verified]**. The no-card free tier reportedly ended on 21 July 2026 ([tracker](https://www.usagepricing.com/blueprint/activity/cerebras-2026-07-21-free-tier-credit-trial)) **[secondary]**. Trial limits: gpt-oss-120b 5 RPM, 1M TPD; qwen-3.8-27b 300 RPM, no daily cap ([rate limits](https://inference-docs.cerebras.ai/support/rate-limits)) **[verified]**. Prices: gpt-oss-120b $0.35/$0.75 per M ([page](https://inference-docs.cerebras.ai/models/openai-oss)); qwen-3.8-27b $0.99/$1.49 per M ([page](https://inference-docs.cerebras.ai/models/qwen-3.8-27b.md)) **[verified]** | gpt-oss-120b: 1M TPD gives about 1,100 per day; $5 gives about **9,000 in total**. qwen-3.8-27b: $5 gives about **4,200 in total** **[estimate]**. Needs a card, so it may break the "no paid services" rule |
| **OpenRouter** `:free` | Free now: `google/gemma-4-31b-it`, `google/gemma-4-26b-a4b-it`, `z-ai/glm-5.3`, `nvidia/nemotron-3-ultra-550b-a55b`, and others. **No free Qwen3, gpt-oss or DeepSeek** ([models API](https://openrouter.ai/api/v1/models), queried today) **[verified]**. Free Gemma 4 routes to "Google AI Studio"; free GLM-5.3 routes to "Decart" at fp4 ([endpoints API](https://openrouter.ai/api/v1/models/z-ai/glm-5.3:free/endpoints)) **[verified]** | 20 RPM. **50 requests per day** with under 10 credits ever bought; 1,000 per day after buying 10 ([limits](https://openrouter.ai/docs/api/reference/limits)) **[verified]** | **50 in total across all free models** |
| **Google AI Studio** (Gemma) | Hosts only `gemma-4-31b-it` and `gemma-4-26b-a4b-it` ([Gemma on Gemini API](https://ai.google.dev/gemma/docs/core/gemma_on_gemini_api)) **[verified]** | Gemma is not in the public rate-limit tables, which point to the logged-in dashboard ([rate limits](https://ai.google.dev/gemini-api/docs/rate-limits.md.txt)) **[verified]**. Forum users report about 1,500 RPD and roughly 16K TPM for Gemma 4 ([thread](https://discuss.ai.google.dev/t/gemma-token-limits-change/174816)) **[unverified]**. Gemma 3 used to be 30 RPM / 15K TPM / 14,400 RPD **[unverified, outdated]** | About 16 per minute by TPM; **about 1,500 per day if the forum figure holds** **[estimate]** |
| **Hugging Face Inference Providers** | Many | **Free users: no monthly credits.** PRO: $2.00 per month ([pricing](https://huggingface.co/docs/inference-providers/pricing)) **[verified]** | **0** |
| **Mistral La Plateforme** | – | **"Free mode … no API usage"**: requests fail with HTTP 402, code 2314 ([usage limits](https://docs.mistral.ai/admin/billing-usage/usage-limits.md)) **[verified]**. The old "Experiment" plan (1 RPS, 500K TPM) is gone | **0** |
| **NVIDIA build.nvidia.com** | Many, including Nemotron | Default **40 RPM and 1,000 trial credits** ([forum](https://forums.developer.nvidia.com/t/request-for-nvidia-build-api-rate-limit-increase-40-200-rpm-personal-development/379068)) **[secondary]** | About 1,000 in total, if one credit pays for one request **[unverified]** |

### 1.2 Terms: may outputs train another model?

| Service | Relevant terms | Reading for us |
|---|---|---|
| Groq | "Outputs are Customer Data", and the customer keeps all IP in outputs (§1, §8.1). §6.3(e) bars using the service to "develop or improve products … that are similar or compete with the Cloud Services". Apps likely used by minors are the customer's legal responsibility (§6.3) ([agreement](https://console.groq.com/docs/legal/services-agreement)) **[verified]** | Allowed. A story model does not compete with an inference cloud |
| Cerebras | Bars using the service "to develop competing products or services". Claims no ownership of outputs. Output may not be presented as human-written ([ToS](https://www.cerebras.ai/terms-of-service), effective 27 Aug 2024) **[verified]** | Allowed, subject to the model licence |
| OpenRouter | Output rights follow each model's terms (§6.1). You must follow each model's terms (§5.1). "Some Models may store or train on your Inputs" ([terms](https://openrouter.ai/terms), 31 Aug 2026) **[verified]** | Follows the model and provider. Free Gemma 4 is served by Google AI Studio, so the Gemini API terms probably apply **[unverified]** |
| Gemini API / AI Studio | "You may not use the Services to develop models that compete with the Services". On unpaid services, Google uses prompts and outputs to improve products, and human reviewers may read them. Users must be 18 or older ([terms](https://aistudio.google.com/docs/terms), effective 23 Mar 2026) **[verified]** | Grey area. A 4B story model hardly competes, but the clause is broad. Avoid it for bulk training data. Self-host Gemma 4 instead, under Apache-2.0 |
| NVIDIA API trial | "Internal testing and evaluation purposes, not in production" (§1.4). No production use of Generated Content (§1.2). §4.12: may not use the service or Generated Content "to develop or improve products or services that compete with the API Service" ([trial terms PDF](https://assets.ngc.nvidia.com/products/api-catalog/legal/NVIDIA%20API%20Trial%20Terms%20of%20Service.pdf)) **[verified]** | Risky. Shipping a model trained on its outputs is arguably production use |

### 1.3 Model licences

- **Qwen3** (for example Qwen3-235B-A22B) is `apache-2.0` ([card](https://huggingface.co/Qwen/Qwen3-235B-A22B)). **Qwen3.8-27B** is Apache-2.0 too ([card](https://huggingface.co/qwen/Qwen3.8-27B)). Its 2.4T sibling has a custom licence ([eWeek](https://www.eweek.com/news/alibaba-qwen3-8-27b-license-apac-china/)) **[verified / secondary]**
- **gpt-oss-120b** is `apache-2.0`. Its usage policy only asks for compliance with applicable law ([card](https://huggingface.co/openai/gpt-oss-120b), [USAGE_POLICY](https://huggingface.co/openai/gpt-oss-120b/raw/main/USAGE_POLICY)) **[verified]**
- **Llama 3.3**: a model trained on Llama outputs and distributed must put **"Llama" at the beginning of its name** and display "Built with Llama" ([licence §1.b.i](https://raw.githubusercontent.com/meta-llama/llama-models/main/models/llama3_3/LICENSE)) **[verified]**
- **Gemma 3 and older** (Gemma Terms): "Model Derivatives" include any model created through "the generation of synthetic data Outputs by Gemma for training that model". A student trained on Gemma 3 outputs therefore inherits the Gemma Terms and their use restrictions. The terms cover Gemma 1–3 and 3n, not Gemma 4 ([terms](https://gemma.ai/resources/terms/), 1 Apr 2026) **[verified]**
- **Gemma 4 is Apache-2.0** ([Gemma 4 licence page](https://ai.google.dev/gemma/docs/gemma_4_license)) **[verified]**, so self-hosted Gemma 4 outputs carry no derivative clause
- **DeepSeek-V3-0324**: "repository and the model weights are licensed under the MIT License" ([card](https://huggingface.co/deepseek-ai/DeepSeek-V3-0324)) **[verified]**
- **GLM-5.3**: an MIT-style grant. A security review applies only to "Model as a Service" operators with more than $10B in revenue ([LICENSE](https://huggingface.co/zai-org/GLM-5.3/raw/main/LICENSE)) **[verified]**
- **Nemotron 3 Ultra**: `openmdw-1.1` ([card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16)) **[verified tag, terms unread]**. The NVIDIA Open Model License says "An output is not a Derivative Model" ([NVIDIA OML](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)) **[verified]**

**Bottom line on APIs.** The free API capacity that is clean to use is tiny: Groq gives about 300 tasks a day, OpenRouter 50. A self-hosted Qwen3-14B-AWQ on two T4s already did 220 tasks in 292 s, about 2,700 an hour (`docs/version-2.md`, teacher-4) **[measured by the project]**. Use APIs to **audit and calibrate judges on small samples**, not to make bulk data.

---

## 2. Self-hosted stronger teachers on Kaggle

### 2.1 Two T4s (sm75, 2 × 16 GB, 2 × 320 GB/s)

- **vLLM on Turing.** The current hardware table marks **AWQ ✅, GPTQ ✅ and Marlin ✅** on Turing, except Marlin MXFP4 ([vLLM quantization docs](https://docs.vllm.ai/en/latest/features/quantization/)). The latest vLLM is **0.35.0, released 8 Dec 2026** ([PyPI](https://pypi.org/pypi/vllm/json)) **[verified]**. The project already runs Qwen3-14B-AWQ on vLLM 0.32.0 at 118 tokens/s per T4.
- An earlier blocker for AWQ in compressed-tensors format ("Min capability: 80. Current capability: 75") was fixed by PR #29732 and tested on 2 × T4 ([issue #29707](https://github.com/vllm-project/vllm/issues/29707)) **[verified]**.
- **Qwen3-32B-AWQ, tensor parallel 2: should load on stock vLLM** **[estimate]**. The weights are about 19 GB, about 9.5 GB per GPU. That leaves roughly 4 GB per GPU for KV cache, about 30K tokens per GPU at about 131 KB per token per GPU (64 layers × 8 KV heads × 128 × 2 × 2 bytes / 2). No published T4 throughput exists. Scaling from the project's 14B numbers (2.3× the weights, PCIe all-reduce, smaller batch), expect **about 80–150 output tokens/s in aggregate, or 500–1,000 tasks an hour** **[estimate]**. Single-stream speed should be in the low tens of tokens/s **[estimate]**.
- **It is not worth it as a writer.** On EQ-Bench Longform v3, Qwen3-32B scores 40.5 against 35.9 for Qwen3-14B (§3). That is 2–3× the cost for a small gain.
- **Qwen3-30B-A3B on T4: uncertain.** No working T4 report exists. A community AWQ quant says `--enable-expert-parallel` is needed even on 2 GPUs ([QuantTrio card](https://huggingface.co/QuantTrio/Qwen3-Coder-30B-A3B-Instruct-AWQ)) **[secondary]**. A 2080 Ti (sm75) project **rejected Qwen3.6-35B-A3B-AWQ because its quality collapsed** (10/60 on its task) ([toolbox](https://github.com/weicj/2080Ti-LLM-Toolbox)) **[secondary]**. Longform v3 puts Qwen3-30B-A3B at 35.6, the same as 14B, so it brings no gain as a writer.
- **The newer, better writers do not run on stock vLLM on Turing.**
  - Gemma 4 uses global attention with head_dim 512. The Triton kernel then needs 98,304 bytes of shared memory, against Turing's 65,536, as of v0.30.0rc1 ([vLLM forum](https://discuss.vllm.ai/t/title-outofresources-shared-memory-98304-65536-on-turing-sm75-global-attention-layers-with-head-dim-512/2990)) **[secondary]**.
  - Qwen3.6/3.8-27B use Gated DeltaNet. On sm75 they need a custom GDN prefill patch (FlashQLA) ([toolbox](https://github.com/weicj/2080Ti-LLM-Toolbox)) **[secondary]**.
  - Fallback: llama.cpp GGUF split across both T4s. It works on Turing but batches poorly **[estimate]**.

### 2.2 Kaggle TPU v5e-8 (8 chips × 16 GB = 128 GB HBM, about 6.5 TB/s in total)

- **Which TPU?** Kaggle's docs page did not render. The project's kernel metadata uses `machine_shape: "TpuV5E8"` (`cloud/render.py`). A third-party script comment says Kaggle moved to v6e-8 in May 2026 **[unverified]**. Check the accelerator list before planning. The project's earlier TPU job sat in the queue and was cancelled (`docs/research/thinking-and-pretraining.md`).
- **Engine.** Use **vLLM TPU** (`vllm-tpu` / `tpu-inference`, now renamed "vLLM JAX"). It needs Python ≥ 3.11 ([quickstart](https://docs.vllm.ai/projects/tpu/en/latest/getting_started/quickstart/)). The latest versions are `vllm-tpu` 0.35.0 (14 Dec 2026) and `tpu-inference` 0.35.0, with nightlies to 21 Dec ([PyPI](https://pypi.org/pypi/tpu-inference/json)) **[verified]**. PyTorch-native TPU serving moved to `vllm-torchtpu` ([blog, 20 Oct 2026](https://vllm.ai/blog/2026-10-20-vllm-torchtpu)). **JetStream is frozen**: its README says it will be archived on 1 Feb 2026 and points to tpu-inference ([README](https://raw.githubusercontent.com/AI-Hypercomputer/JetStream/main/README.md)) **[verified]**.
- **Support matrix** (updated 2026-10-22) ([repo](https://github.com/vllm-project/tpu-inference)) **[verified]**:
  - These pass unit, correctness and performance tests: Qwen3-32B, Qwen3-30B-A3B, **gemma-4-31B-it, gemma-4-26B-A4B-it** and Llama-3.3-70B.
  - gpt-oss-120b passes unit and correctness tests, but performance is untested ("❓").
  - Qwen3-235B-A22B is not listed. Qwen3.8-27B is not listed; only Qwen3.5-397B passes, and Qwen3.8-2.4T is untested.
  - Quantization on v5e/v6e is only **INT4 AWQ (W4A16) and INT8 W8A8**. **MXFP4 is v7 only.**
  - Known issues: the Qwen3-32B nightly unit test fails, and Torchax single-host tensor parallelism fails.
- **v5e status conflicts.** The tpu-inference README lists v5e as "Recommended". The vLLM blog of 20 Oct 2026 says "v6e, v5e, and v5p are experimental" ([blog](https://vllm.ai/blog/2026-10-20-vllm-torchtpu)) **[verified]**. Colab/Kaggle images also need dependency pins, for example `flax==0.12.8` ([KerasHub guide](https://keras.io/keras_hub/guides/serving_with_vllm/)) **[verified]**.
- **What fits on 128 GB** **[estimate]**:
  - **Qwen3-32B BF16** (about 66 GB, TP=8): fits. It is verified on a v6e-4, which also has 128 GB ([recipe](https://recipes.vllm.ai/Qwen/Qwen3-32B.md)).
  - **Gemma-4-31B BF16** (about 62 GB): fits, and it is perf-tested on TPU.
  - **Qwen3-30B-A3B BF16** (about 61 GB): fits.
  - **Qwen3-235B-A22B**: BF16 is about 470 GB and INT4 about 120 GB, which leaves almost nothing for KV cache. **Not practical.**
  - **gpt-oss-120b**: MXFP4 is v7-only, and BF16 is about 234 GB. **Does not fit.** It is also a weak writer and judge (§3).
- **Throughput.** No v5e numbers are published.
  - Google's tuning guide measured Gemma-3-27B BF16 on a v6e-4 at **1,126.5 output tok/s, 5.63 req/s**, with 1,500 tokens in and 200 out ([guide](https://cloud.google.com/blog/topics/developers-practitioners/vllm-performance-tuning-the-ultimate-guide-to-xpu-inference-configuration)) **[verified]**.
  - A v5e-8 has about the same total HBM bandwidth (8 × 819 GB/s against 4 × 1.64 TB/s) but about 43% of the compute.
  - Expect **roughly 800–2,000 output tok/s for a 27–32B BF16 model, about 1,500–3,500 of our tasks per TPU hour** **[estimate]**. That is about 2–6× what two T4s give for a 32B model.

---

## 3. Which open models write and judge best

### 3.1 EQ-Bench Creative Writing v3 and Longform v3

Both are judged by Claude, with pairwise Elo plus a rubric ([about](https://eqbench.com/about.html)). The data was read from the site's JS files: [CW v3](https://eqbench.com/creative_writing.js) (149 models) and [Longform](https://eqbench.com/creative_writing_longform.js) (146) **[verified]**.

| Model | CW v3 Elo / rubric (rank of 149) | Longform v3 score (of 100) | Judgemark v4 (rank of 42) |
|---|---|---|---|
| GLM-5.3 | 2077.8 / 16.44 (7) | 81.8 | 0.726 (16) |
| Kimi-K2-Instruct | 1665.6 / 14.99 (46) | 68.1 | – |
| Qwen3.8-27B (Apache-2.0) | 1670.1 / 12.96 (45) | 53.3 | 0.674 (21) |
| Nemotron-3-Ultra NVFP4 | 1691.7 / 14.69 (40) | – | 0.529 (30) |
| DeepSeek-V3-0324 | 1472.1 / 13.16 (77) | 60.1 | – |
| Qwen3-235B-A22B (thinking) / Instruct-2507 | 1366.3 / 12.76 (93) | 57.4 (Instruct-2507) | – |
| **Gemma-4-31B-it (Apache-2.0)** | 1368.5 / 13.60 (92) | **56.5** | **0.723 (17)** |
| Gemma-4-26B-A4B-it | 1305.1 / 13.17 (101) | 50.7 | 0.530 (29) |
| Gemma-4-12B-it | 1289.5 / 12.38 (102) | 48.7 | – |
| Gemma-3-27B-it | 1266.4 / 11.74 (105) | 41.9 | – |
| Mistral-Small-3.2-24B | 1256.2 / 11.44 (108) | 41.6 | – |
| **Qwen3-32B** | not listed | **40.5** | – |
| **Qwen3-14B** (our teacher) | not listed | **35.9** | – |
| Qwen3-30B-A3B | not listed | 35.6 | – |
| gpt-oss-120b | 955.9 / 9.57 (127) | 35.8 | **0.155 (42, last)** |
| Gemma-3-4b-it | 1065.7 / 10.83 (123) | 34.4 | – |
| Qwen3-4B | not listed | **17.0** | – |
| Llama-3.3-70B | not listed | not listed | – |

- **Where 14B and 32B sit.** On Longform, Qwen3-14B (35.9) and 32B (40.5) rank near the bottom third. The cheapest real step up is Gemma-4-31B (56.5) or Qwen3.8-27B (53.3), both Apache-2.0.
- **Judges.** [Judgemark v4](https://eqbench.com/judgemark-v4.js) tests how well a judge's scores separate strong writing from weak ([page](https://eqbench.com/judgemark-v4.html)) **[verified]**. **Gemma-4-31B-it is the best open judge that fits our hardware (0.723).** **gpt-oss-120b is last of 42 (0.155)**, so do not use it as a writing judge.
- **Small models, vendor numbers** (Qwen's own model cards, not independent) **[verified as published]**:
  - [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507): Creative Writing v3 **83.5** against **53.6** for Qwen3-4B non-thinking; WritingBench 83.4 against 68.5; IFEval 83.4 against 81.2.
  - [Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507): CW v3 86.0 against 68.1 for the original non-thinking mode.
  - If our ladder used the original Qwen3-4B, **the 2507 4B is an untested and possibly much better student base.**
- **WritingBench** (1,000 queries, 6 domains; the critic reaches 84% agreement with humans; mostly business and academic writing) is less relevant. Its useful result: **fine-tuning on a critic-filtered 12K subset beat the full 24K set** for Llama-3.1-8B and Qwen-2.5-7B ([paper](https://arxiv.org/abs/2503.05244), [HTML](https://arxiv.org/html/2503.05244v4)) **[verified]**.

### 3.2 How well judges agree with the truth

- **JudgeBench** (ICLR 2025) ([paper](https://arxiv.org/html/2410.12784v2)) **[verified]**:
  - On objectively labelled pairs (50% is random): GPT-4o 56.57, Llama-3.1-70B 52.29, Llama-3.1-405B 56.86, Claude-3.5-Sonnet 64.29, o3-mini-high 80.86.
  - **"For a fixed model, the judge's accuracy closely mirrors that of the solver."** A judge rarely checks well beyond what it can do itself. That fits our Qwen3-14B judge at 29% precision, the same as the base rate.
- **RewardBench 2** (ICLR 2026; best-of-4, random = 25%) ([paper](https://arxiv.org/html/2506.01937v2)) **[verified]**:
  - Scores are about 20 points below RewardBench 1.
  - On **Precise IF** (verifiable constraints): Claude Opus 4 41.9, Gemini-2.5-Pro 61.9, Skywork-Reward-V2-Qwen3-8B 50.0. **Even frontier judges miss precise constraints, so word and paragraph rules belong in code.**
- **FlawedFictions** (plot-hole detection, balanced, 50% = random; human = 0.76) ([paper](https://arxiv.org/html/2504.11900v3)) **[verified]**:
  - Qwen2.5-32B 0.53; Llama-3.3-70B 0.57; DeepSeek-R1-Qwen-32B 0.56; GPT-4o with CoT 0.64; o1 0.70; Claude 3.5 Sonnet 0.76.
  - **A DeBERTa-v3-large MNLI contradiction detector scores 0.53**, about random, with many false positives.
  - LLM-generated stories show plot holes at more than twice the rate of human-written originals, and summaries more than 50% more.
- **LitBench** (EACL 2026) ([paper](https://arxiv.org/abs/2507.00769)) **[secondary]**: on 2,480 human-labelled story pairs, the best off-the-shelf judge (Claude-3.7-Sonnet) agrees with humans **73%**. Reward models trained on **43,827 pairs** reach **78%**. Distilled chain of thought hurt.
- **Chhun et al.** (TACL) ([abs](https://arxiv.org/abs/2405.13769)) **[verified]**: LLMs beat older metrics at system-level story evaluation but "struggle at providing satisfactory explanations".

---

## 4. Getting true data from a flawed teacher

1. **Rejection sampling and best-of-n with code verifiers.**
   - AutoIF turns instruction-following checks into code plus unit tests, then rejection-samples SFT and DPO data from Qwen2 and Llama3 ([abs](https://arxiv.org/abs/2406.13542)) **[verified]**.
   - ReST-EM (generate, keep what passes a binary check, fine-tune, repeat) "significantly surpasses fine-tuning only on human data" ([abs](https://arxiv.org/abs/2312.06585)) **[verified]**.
   - CoScript (ACL 2023) over-generates and filters for constraints; it made small models good constrained planners. PLASMA adds verifier-guided decoding and reports 93% / 86% validity ([CoScript](https://aclanthology.org/2023.acl-long.236), [PLASMA](https://arxiv.org/abs/2305.19472)) **[secondary]**.
   - For us: verify words, paragraphs, length and the named character in code. Treat plot rules as claims that must quote evidence; the project already does this.
   - Yield arithmetic: if 12–38% of stories are fully true, best-of-4 per request, with a perfect filter, gives P(at least one true) = 1 − (1 − p)^4 = **40–85%** **[estimate]**. The filter's precision is the bottleneck, not the generation volume.
2. **Critique and revise.**
   - Intrinsic self-correction does not reliably help: "LLMs struggle to self-correct their responses without external feedback" ([Huang et al., ICLR 2024](https://arxiv.org/abs/2310.01798)).
   - The TACL survey: self-correction "works well in tasks that can use reliable external feedback" ([Kamoi et al.](https://arxiv.org/abs/2406.01297)) **[verified]**.
   - **Key result: models "cannot find reasoning errors, but can correct them given the error location".** Backtracking already helps when mistake location is only **60–70% accurate**, and a small trained classifier located mistakes better than prompting a large model ([Tyen et al., ACL Findings 2024](https://arxiv.org/html/2311.08516v3)) **[verified]**.
   - So: code or a strong judge **locates** the fault (which rule, which sentence), and the teacher **rewrites** that part.
   - Self-Refine reports about +20% absolute, but only with GPT-3.5/4-class models ([abs](https://arxiv.org/abs/2303.17651)) **[verified]**. No evidence shows 14–32B self-critique catching plot faults. FlawedFictions suggests it does not.
3. **Plan, then write, with checks.**
   - Re3 (plan, then draft, then rerank, then edit): **+14% absolute** coherent plot and **+20%** premise relevance in human evaluation ([abs](https://arxiv.org/abs/2210.06774)).
   - DOC (detailed outline plus controller) over Re3: **+22.5%** plot coherence, **+28.2%** outline relevance, **+20.7%** interestingness ([abs](https://arxiv.org/abs/2212.10077)) **[verified]**.
   - For us: write a three-beat plan that encodes the plot rule (for example "trouble 1 / 2 / 3, each bigger"), check the plan in code or with the judge, then write the story from it. A plan is short and is checked more cheaply than a story.
4. **Story consistency checkers.**
   - SCORE tracks item states (active, lost, destroyed) and flags reappearances ([HTML](https://arxiv.org/html/2503.23512v5)). ConStory-Checker is a three-stage LLM pipeline ([abs](https://arxiv.org/abs/2603.05890)) **[secondary]**.
   - NLI alone is near random on plot holes (0.53 in FlawedFictions). Use state tracking only for things code can extract, such as who holds what and which characters are present.
5. **Small reward model or classifier from a few hundred labels.**
   - No source shows a few hundred labels giving a reliable story-logic classifier. LitBench needed about 44K pairs for 78%.
   - What a few hundred labels **can** do: (a) measure a judge's precision and recall with honest intervals; (b) correct a biased judge's pass-rate estimate with **prediction-powered inference**, which pairs a small gold set with many model labels for valid confidence intervals ([abs](https://arxiv.org/abs/2301.09633)) **[verified]**; (c) pick thresholds.
   - Sizing **[estimate]**: 300 labels at a 30% positive rate give about 90 positives, and a precision of about 0.8 measured on them carries a ±0.08 95% interval.
   - SetFit-style few-shot classifiers are fine for surface properties, not for plot logic **[unverified for this task]**.

---

## 5. Noisy data and SFT

- **Noise hurts SFT directly.** RobustFT trained on labels that were 30%, 50% or 70% noisy ([HTML](https://arxiv.org/html/2412.14922v1)) **[verified]**. MMLU fell to **59.5 / 47.5 / 37.3**, against **65.3 for the untuned model**. ARC fell to 70.7 / 61.7 / 47.5 against 82.7. Even 30% noise left the model below its starting point.
- **Imitation copies style, not correctness.** Imitation models "are adept at mimicking ChatGPT's style but not its factuality", and human raters miss the gap ([Gudibande et al.](https://arxiv.org/abs/2305.15717)) **[verified]**. A student trained on our 12–38%-true teacher data will learn the teacher's contradictions and reversed rules.
- **Counterpoint (format, not content).** Long chain-of-thought SFT on samples with **wrong final answers** lost only 3.2%; corrupting the structure hurt a lot ([Li et al. 2025](https://arxiv.org/abs/2502.07374)) **[verified]**. That was reasoning style on a 32B model. Our faults are in the content we want the student to produce, so this does not transfer.
- **Weak-to-strong** (a GPT-4 student with GPT-2 labels recovers close to GPT-3.5) ([abs](https://arxiv.org/abs/2312.09390)) **[verified]** is the reverse of our case: our student is weaker than the teacher. Do not expect it to "rise above" the noise.
- **Smaller clean sets beat bigger noisy ones**:
  - **LIMA**: 1,000 curated examples; in a 7B ablation, filtered data beat unfiltered by about 0.5 on a 6-point scale, and "doubling the training set does not improve response quality" ([abs](https://arxiv.org/abs/2305.11206), [HTML](https://ar5iv.labs.arxiv.org/html/2305.11206)).
  - **AlpaGasus**: 9K filtered from 52K "significantly outperforms" Alpaca, and trains in 14 instead of 80 minutes ([abs](https://arxiv.org/abs/2307.08701)).
  - **Instruction Mining**: 2,532 of 100K chosen, with double descent seen ([abs](https://arxiv.org/abs/2307.06290)).
  - **Superfiltering**: a GPT-2 filter's 5% subset beat 100% of Alpaca ([HTML](https://arxiv.org/html/2402.00530)) **[verified]**.
  - Caveat: these filter for helpfulness as judged by GPT-4, not for logical truth.
- **Narrow distillation can beat the teacher.** A 770M T5 beat few-shot 540B PaLM using 80% of the data ([Distilling step-by-step](https://arxiv.org/abs/2305.02301)). Impossible Distillation's 770M model "consistently outperforms strong baselines", sometimes ChatGPT ([abs](https://arxiv.org/abs/2305.16635)) **[verified]**. These students learned from **filtered** data.
- **Answer to "does 40%-true data get close to teacher level?"** No evidence says it does. It probably teaches the faults. **Filter to verified-true examples, even if that leaves only 2–5K.** LIMA-scale sets suffice for format and style **[estimate]**.

---

## 6. Free hosting for the demo

- **Hugging Face Spaces changed.** "Gradio and Docker Spaces run on compute and require a paid plan to create". Static Spaces stay free. Free accounts "can still host up to 2 Gradio Spaces running on ZeroGPU". CPU Basic is 2 vCPU, 16 GB RAM and 50 GB of non-persistent disk ([Spaces overview](https://huggingface.co/docs/hub/spaces-overview)) **[verified]**. Users report 402 errors on new cpu-basic Spaces since about July 2026, and staff confirm it ([forum](https://discuss.huggingface.co/t/new-free-accounts-cannot-create-cpu-basic-gradio-spaces-only-zerogpu-available/177629)) **[secondary]**.
- **ZeroGPU** (free for accounts older than 30 days with a verified email; at most 2 Spaces) ([docs](https://huggingface.co/docs/hub/spaces-zerogpu)) **[verified]**:
  - Hardware: **half an RTX Pro 6000 Blackwell, 48 GB**.
  - Gradio only, PyTorch 2.8 or later, 60 s default per call, no `torch.compile`.
  - Daily visitor quota: **2 min unauthenticated, 5 min free account**, 40 min PRO.
  - A 4B BF16 model writing about 330 tokens should take a few seconds, so **about 20–40 stories per anonymous visitor per day** **[estimate]**.
  - **This is the only free way found to serve a 4B student at GPU speed.**
- **Streamlit Community Cloud**: "690MB minimum, 2.7GBs maximum" memory; CPU "0.078 cores minimum, 2 cores maximum"; storage up to 50 GB; apps sleep after 12 h without traffic ([docs](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)) **[verified]**. Model files ([bartowski 1.7B GGUF](https://huggingface.co/bartowski/Qwen_Qwen3-1.7B-GGUF), [4B GGUF](https://huggingface.co/b4ph/qwen3-4b-lowram-bench)) **[secondary]**:
  - Qwen3-1.7B Q4_K_M is **1.28 GB**, so it fits.
  - Qwen3-4B Q4_K_M is **2.50 GB** and needs about 3 GB of RAM, so it **does not fit in 2.7 GB** with Python.
- **llama.cpp on 2 vCPUs.** No published 2-vCPU benchmark exists for Qwen3-1.7B or 4B **[unverified]**. Proxies:
  - Qwen3-0.6B Q8_0 at 16.6 tok/s on one EPYC thread (in `docs/research/notes/thinking-in-small-models.md`).
  - Qwen2.5-1.5B Q4_K_M at about 22.6 tok/s and Llama-3.2-3B at 11.3 on an 8-core RK3588 ([search summary of the Radxa forum](https://forum.radxa.com/t/llama-cpp-benchmarks/27813/4)) **[secondary]**.
  - Bandwidth estimate for 2 shared vCPUs: **1.7B Q4_K_M at about 6–12 tok/s, so a 250-word story takes 30–60 s; 4B Q4_K_M at about 3–6 tok/s, so 60–110 s, plus slow prompt processing** **[estimate]**. Prompt processing on 2 cores is also slow.
  - Verdict: a 1.7B student can be served on free CPU, slowly. **A 4B student needs ZeroGPU**, or a static in-browser (WebGPU) page, which is untested.

---

## 7. Is 80% under strict blind AI review realistic for ≤ 4B?

- **Our own ceiling evidence** (`docs/version-2.md`). Real stories passed **9/12** (Wilson 95% interval 47–91%) with the strict pair K/L used for the ladder. Other pairs passed 11/12, 12/15, 12/12 and 12/12. **Pooled: 56/63 = 88.9% (79–95%).** Reviewer strictness varies between pairs as much as models do.
- **Ceiling arithmetic** **[estimate]**. If both reviewers accept a truly good story with probability a, the measured rate is at most a × (true quality).
  - The gate (96/120 = 80%) then needs true quality ≥ 0.80 / a: **impossible at a = 0.75**, **90% at a = 0.889**, 87% at a = 0.917.
  - Sampling noise on 120: a measured rate of 0.80 clears 96 only 55% of the time, 0.85 clears it 95% of the time, and 0.75 only 12%.
  - **Passing reliably needs a measured rate of about 85%, which means true quality of about 95% with a pooled-average reviewer pair.**
- **External evidence on reviewer noise**:
  - HANNA (1,056 stories, 3 crowd raters): ICC2k is only **0.28–0.56** by criterion, and coherence is 0.29 ([COLING 2022](https://aclanthology.org/2022.coling-1.509.pdf)) **[verified]**.
  - LLM judges flip on repeats: a **13.6%** mean pairwise flip rate, 28% of questions above 20%, and about 11 trials needed for a stable majority ([Coin Flip Judge](https://arxiv.org/abs/2606.13685)) **[verified abstract]**; "low intra-rater reliability" ([Rating Roulette](https://arxiv.org/abs/2510.27106)) **[verified abstract]**.
- **Capability evidence**:
  - Untouched Qwen3-4B passes 24/60 (40%, 29–53%); 14B-AWQ passes 37/60 (62%, 49–73%) (project).
  - Narrow distilled students can beat much larger generalists (§5). Going from 40% to above 90% true quality is still a very large jump that nobody has published for creative tasks with several constraints.
  - CS4 finds models balance instruction-following against narrative coherence differently as constraints grow ([abs](https://arxiv.org/abs/2410.04197)) **[verified abstract]**.
- **Verdict.** 80% on 120 sealed requests is **not realistic under a reviewer pair that rejects 25% of real stories**. It is a stretch even under the pooled 89% reviewer pair. Before chasing it, either (a) fix the reviewer rubric so good real stories pass at least 95%, using parts that are mechanical (titles, word forms) and are checked in code, or (b) restate the gate relative to real stories under the same reviewers. This is Sumit's decision.

---

## Open items I could not verify

- Kaggle's current TPU generation (v5e-8 or v6e-8), and its TPU session and queue rules.
- Live Gemma 4 limits on the Gemini API free tier.
- NVIDIA credit cost per request.
- Any measured T4 throughput for Qwen3-32B-AWQ or Qwen3-30B-A3B. Any v5e throughput for 27–32B models.
- llama.cpp speed on 2 vCPUs. Independent checks of the Qwen3-4B-Instruct-2507 writing claims.
- Whether tpu-inference runs Qwen3.8-27B (Gated DeltaNet) on v5e.
- Qwen4-35B-A3B (released about 4 Dec 2026, reported Apache-2.0 ([tech-insider](https://tech-insider.org/new-ai-models-december-qwen4-35b-a3b-glm-5-4-minimax-m4-weights/)) **[secondary]**): no benchmark or hardware data yet.
