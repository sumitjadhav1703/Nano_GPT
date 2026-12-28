# Version 3: our own 500M story model, trained from scratch on the free Kaggle TPU, then 1B

## Context

**The problem: size.** Our 33M model writes fluent stories but cannot follow open requests.
- It passes 2–4 of 60 in every review; real stories pass 11 of 12.
- Varied data did not help (review 8).
- On requests like its training ones it passed 7 of 40. Its helper passed 36 of 40.

**What size buys.** The Qwen3 models on the same test:

| Qwen3 model | Passed (of 60) |
|---|---:|
| 0.6B | 0 |
| 1.7B | 8 |
| 4B | 21–24 |
| 14B | 37–38 |

Those models read 36 trillion tokens; we can afford about 20 billion. Ours only has to do one thing well, but it will know much less in general.

**Sumit's decisions, 24 Dec:**
- 500M first. 1B only if the speed test and the 500M result justify it.
- Kaggle only: no free APIs, no Google TPU Research Cloud.
- Our own model, from random weights.

**The process.** Research first (done: two reports, plus the earlier notes on pretraining, MoE and thinking). Then small proxy models to choose every setting. Only then the main run.

The full notes, with a source for every figure: [architecture and compute](research/notes/v3-architecture.md) and [data](research/notes/v3-data.md). Earlier notes: [pretraining on free hardware](research/notes/pretraining-on-free-hardware.md), [Mixture of Experts](research/notes/mixture-of-experts.md) and [thinking in small models](research/notes/thinking-in-small-models.md).

## Compute: what is possible for free

All figures are estimates from 6 × parameters × tokens.

| Run | 2×T4 (19 TFLOPS, measured) | TPU v5e-8 at 40% MFU | at 15% |
|---|---:|---:|---:|
| 125M × 5B tokens | 54 h | 1.7 h | 4.4 h |
| 500M × 20B | 860 h | 26 h | 70 h |
| 1B × 20B | 1,700 h | 53 h | 140 h |

- The Kaggle TPU v5e-8 has 8 chips, 1,576 TFLOPS peak and 128 GB of memory.
- We get about 20 TPU hours a week, in sessions of up to 9 hours, one at a time, with 20 GB of saved output. These are second-hand figures; check them on Kaggle.
- **Training goes on the TPU. The T4s make request data and score models.**
- Small-model MFU on the v5e is unpublished, so step 3 measures it before anything else is fixed. The two reports differ by 4× on TPU hours for exactly this reason.

## The recommended design

Everything here is a starting point. Steps 5 and 6 test it.

| Part | 500M (main) | 1B (stretch) | Why |
|---|---|---|---|
| Shape | 28 layers × 1280, 10 query / 2 KV heads (head 128), SwiGLU 3584, about 537M params | 32 × 1536, 12/4 heads, SwiGLU 5120, about 1.0B params | Deep and thin wins below 1B (MobileLLM: 30 layers beat 12 at 125M); GQA |
| Kept from v2 | RMSNorm, QK-norm, RoPE, tied embeddings, no biases | same | All in `storygpt/model.py` already; QK-norm and tying are the stability and size wins |
| New | `kv_heads` (GQA), RoPE θ 1e5, 32k byte-level BPE trained on the final mix, context 2048, packing with an intra-document mask | same | 4k vocab only suits tiny-word stories; 2048 leaves room for 300–600 words plus request and plan |
| Optimizer | AdamW (0.9, 0.95), ε 1e-8, weight decay 0.1 (none on embeddings and norms), clip 1.0, z-loss 1e-4 | same | OLMo 2 stability set. Muon gains only 1.1× at 1B and hurts AdamW fine-tuning, so it is tested only as a proxy arm |
| Rate and batch | Peak about 1.5e-3, batch about 0.5M tokens, from the Step Law prior | about 1e-3 | Checked by the sweep in step 5 |
| Schedule | WSD: 1% warmup, flat, 1−sqrt decay over the last 20% | same | A flat checkpoint can be extended or branched. The decay doubles as the story anneal |
| Precision | bf16 compute, fp32 master weights and optimizer | same | TPU-native |
| Framework | MaxText on JAX, own config, own tokenizer and data | same | PyTorch/XLA is archived. MaxText has a Qwen3-style decoder, WSD, z-loss, packing and high v5e MFU |

**Our own model, still.** MaxText is only the trainer. The shape, data, tokenizer and weights are ours, from random initialization.

Weights convert to our PyTorch `StoryGPT`, so `storygpt/generate.py`, `storygpt/checks.py` and the review scripts keep working.

**Left out, with reasons:**
- **Mixture of Experts.** OLMoE's 6.9B total parameters do not fit v5e-8 with optimizer state, and the gain goes mostly to memorization, not plot logic. It gets one proxy arm in step 6; adopt it only if it beats dense by at least 0.03 nats at equal compute.
- **Multi-token prediction.** It hurts at 0.3B.
- **Hybrid or linear attention, very large vocabularies.** They pay only with long context.
- **Long "thinking".** It gives no gain at 3B or below.
- **"Thinking" in the useful form:** a short plan of 20–50 tokens before the story. It is the plan arm in step 9, and costs only data format.

## Data (about 9–15B unique tokens with usable licences; no source repeats more than 4 times)

**Phase 1, main pretraining (0–80% of tokens):**

| Group | Share | Sources |
|---|---:|---|
| General | 52.5% | FineWeb-Edu 32.5%, DCLM 10%, Cosmopedia v2 textbooks 7%, Wikipedia 3% |
| Narrative | 42.5% | Cosmopedia stories 20%, Gutenberg children's books 10%, SimpleStories 7.5%, TinyStories GPT-4 clean 5% |
| Request → story | 5% | TinyStoriesInstruct, Cosmopedia prompt → story, templated SimpleStories attributes |

**Phase 2, the anneal (WSD decay, last 20%):**

| Group | Share |
|---|---:|
| Children's stories | 45% |
| Request → (plan) → story | 15% |
| Other narrative | 10% |
| General replay | 30% |

The request → (plan) → story group draws on:
- templated pairs;
- backtranslated pairs, where the helper writes a request for an existing story (4–6× cheaper per pair);
- our 10k Qwen pairs.

**Phase 3, fine-tuning:** 50k–200k checked request → (plan) → story pairs, loss on the answer only. These come from:
- the existing 10k open pairs;
- new open pairs from Qwen3-14B-AWQ on the T4s, about 1,100 kept per GPU hour, so about 25–30k a week;
- backtranslated pairs.

**Rules:**
- Licences:
  - Avoid WritingPrompts (Reddit) and Nemotron-CC (gated terms).
  - Avoid any set written by Claude or Gemini, and the Gemini traces inside Dolmino.
  - Generators are limited to Apache-2.0 or MIT models (Qwen3, Gemma 4, gpt-oss). Gemma 1–3 and Llama are out because of their derivative and naming terms.
- Data quality:
  - Deduplicate with MinHash, as datatrove does or with our `NearMatches`.
  - Run the existing embargo and leak checks against all evaluation requests. The 120 sealed requests are checked only by code, as before, never read.
- Storage: 20–40 GB as uint16 shards in private Kaggle datasets, each under the 20 GB output cap. They are built on Kaggle CPU sessions, never on the Mac.

## Steps and gates

Each step is TDD first, with a separate planted-bug check on new code. Each job checks cloud state before launch and receipt hashes after.

### Week 0, now until 26 Dec (no GPU; the TPU quota is unused)

**Step 1. Write it down.** Commit `docs/version-3.md`, with this plan, the gates and a run record. Add the two research notes under `docs/research/`. Update `AGENTS.md` (version 3 scope, TPU allowed), the handoff and memory.

**Step 2. Model and conversion code.**
- In `storygpt/model.py`: add `kv_heads` and the intra-document mask. The defaults keep v2 checkpoints loading.
- New `storygpt/maxtext.py`:
  - writes a MaxText config from our `Config`;
  - converts a MaxText (Orbax) checkpoint into `StoryGPT` weights.
- Test: a tiny random model gives the same logits in JAX and PyTorch, on CPU, forward only.

**Step 3. TPU speed and resume test (about 1 TPU hour).**
- New `cloud/tpu_bench.py` job, rendered by `cloud/render.py` with `machine_shape TpuV5E8`. It records:
  - chip type, `free -h`, disk, MaxText install time;
  - synthetic-data MFU at 125M, 500M and 1B;
  - Orbax save and restore time for a 500M checkpoint;
  - a kill-and-resume drill.
- **Gate G1:**

  | MFU at 500M | What follows |
  |---|---|
  | 30% or more | Plan as written |
  | 15–30% | 500M × 10–15B |
  | Under 15%, or MaxText will not install | Try TorchTPU or a small own JAX trainer once, then report to Sumit |

### Week 1 (26 Dec – 1 Jan)

**Step 4. Data build (Kaggle CPU) and new evaluation sets.**
- New `cloud/corpus_v3.py` and `storygpt/corpus.py`. They reuse `storygpt/data.py` (`clean_story`, `NearMatches`, `Embargo`, `pack`, `write_rows`).
- Steps: download → filter → dedupe → leak check → train the 32k tokenizer (`storygpt/tokenizer.py` gains a vocab-size option) → write shards and a manifest with hashes.
- Then sample 100 documents per source and read them.
- Evaluation, fixed before any training:
  - held-out story loss per source;
  - LAMBADA, HellaSwag and ARC-Easy, small subsets scored from answer log-probabilities;
  - the 200 dev requests (code checks) and the 60 tuning requests.

**Step 5. Learning rate and batch sweep.**
- 50M proxy on a T4 with `cloud/train.py`. 125M proxy on the TPU.
- For each: 3–5 rates × 1–2B tokens, and AdamW against Muon.
- Fit the trend across the two sizes, then check 3 rates at 500M for about 0.5B tokens each.
- Cost: about 6 TPU hours and 6 GPU hours.

**Step 6. Data and architecture ablations, on the 125M proxy, about 2B tokens each.**
- Story share of 30%, 45% or 60%.
- Deep-thin against wide, at equal parameters.
- Dense against MoE at equal active compute.
- Anneal on stories against no anneal, branched from one checkpoint.
- Change one thing at a time. Choose on held-out story loss plus the small benchmarks. DataDecide: 150M proxies choose right for 1B about 80% of the time.
- Cost: about 8 TPU hours. Meanwhile the T4s make fine-tune data (steps 4 and 9, about 20 GPU hours).

**Gate G2:** every setting is chosen from measured numbers and written in `docs/version-3.md`. Before the main run, ask Sumit, with the measured MFU, the planned tokens and the hours.

### Weeks 2–4

**Step 7. Main 500M run.**
- About 20B tokens, to be adjusted at G1. It runs over 3–5 sessions of 9 hours, resuming from Orbax checkpoints carried between sessions as kernel outputs.
- Checkpoints every hour or so are about 6.4 GB; keep the last two.
- Each session logs loss, throughput and the small benchmarks. A loss spike or NaN stops the run, as `check_health` does now.
- The decay is the story-heavy anneal (phase 2).
- Cost: about 26–45 TPU hours, depending on MFU. That is 2–3 weeks of quota.

**Step 8. Base model check.**
- Convert to `StoryGPT`, then generate on CPU (no optimizer step).
- Run the code checks and held-out loss.
- Compare against the 33M on the same 60 + 200 requests.

### Weeks 4–5

**Step 9. Fine-tune.**
- Two arms: story only, and plan then story. Peak rate about 1e-4 to 2e-4, 2–4 passes.
- Run on the TPU, because bf16 to fp16 fine-tuning on a T4 risks overflow. The T4 is used only if a test shows fp16 is stable.
- Cost: about 3–5 TPU hours.

**Step 10. Review 9.**
- Code checks on the 200 dev requests.
- A blind review of the 60 tuning requests by two reviewers, with 12 real stories, the 33M arm and both new arms.
- Use the `review8.py` method: frozen hashes, paired tests, 95% ranges, and the single-try rate beside any retry rate.
- **Gate G3:** at least 30 of 60 is the first milestone. **Report to Sumit either way.**
- Next options:
  - checklist-graded DPO on the T4s;
  - best-of-4;
  - the 1B run, if MFU and quota allow about 50–60 TPU hours;
  - 500M on more tokens instead.

## What Sumit approved on 24 December 2026

- Version 3 docs, code and tests on `v2-story-gpt`, with commits and pushes.
- Private Kaggle jobs:
  - **the TPU branch:** benchmark, proxies and ablations, about 15 TPU hours;
  - CPU data builds;
  - T4 helper data and proxies;
  - downloading the public datasets and Apache-2.0 models listed above, on Kaggle only.
- Up to two subagents at a time, for building, planted-bug testing and reviews.

## Still ask Sumit before

- The main 500M run (G2), the 1B run, and any MoE beyond the proxy arm.
- Merging to `main`, changing the demo, publishing a model, opening the 120 sealed requests.

## Verification

- **Local, per step:** the full local suite, run in parallel parts at low priority. Every new path gets a failing test first.
- **Hashes:** the protected files' hashes stay unchanged, and `git ls-files artifacts` stays empty.
- **Equivalence:** the JAX and PyTorch logits match on a tiny model, on CPU.
- **Cloud:** each job's receipt hash is checked. The resume drill passes before step 7.
- **Data:** a manifest with per-source counts and hashes, the leak check run, and 100 documents per source read.
- **Results:** reported with sample sizes and 95% ranges, one change at a time. Estimates are labelled as estimates.

## Risks

- **TPU speed is unknown.** At 15% MFU, 500M × 20B does not fit 3 weeks. G1 cuts the plan down before any big spend.
- **TPU queues** can be long, and lost sessions cost quota. Hourly checkpoints limit the loss to about 1 hour.
- **MaxText setup on Kaggle may break.** The fallback is TorchTPU, or a small JAX trainer of our own.
- **Honest expectation:** a 500M model on 20B tokens should beat the 33M clearly. I can't promise the 30-of-60 milestone. Qwen3-1.7B, trained on 36T tokens, scored 8, but that was zero-shot on our task. Ours is trained for this task.
- **OpenAI-generated sets** (TinyStories, SimpleStories) carry OpenAI's terms. That is fine for this private work; it must be checked before any weights are published.

## Run record

### 24 December 2026: plan approved

- Sumit approved this plan. His choices: 500M first, then 1B; Kaggle only; no free API accounts; no Google TPU Research Cloud.
- Two research reports were written and checked against the earlier notes. They disagree by about 4× on TPU hours, because nobody has published the MFU of a small model on the v5e. Step 3 measures it.
- The old TPU teacher job `storygpt-v2-teacher-tpu` was cancelled while still queued on 21 December, so no TPU job of ours has run yet.

### 24 December 2026: Colab checked as a second TPU source

The Kaggle TPU bench job waited in the queue for hours; Sumit reports TPU queues of 1–3 days. So free Colab was checked.

- **What the free account offers.** The runtime dialog lists CPU, a T4 GPU and a **v5e-1 TPU**: one chip, 197 TFLOPS bf16, 16 GB. The v6e-1, L4, A100, H100 and G4 are greyed out. Free limits are not published; sessions last at most 12 hours, and heavy users are paused for a day or more ([Colab FAQ](https://research.google.com/colaboratory/faq.html), [v5e-1 replaced v2-8](https://github.com/googlecolab/colabtools/issues/5566)).
- **The official Colab CLI** ([README](https://github.com/googlecolab/google-colab-cli)) runs scripts on Colab runtimes from a Mac terminal: `colab new --tpu v5e1`, `colab exec -f FILE`, `colab upload`, `colab download`, `colab drivemount`, `colab stop`. Sign-in is OAuth in the user's own browser. The README does not say whether free users get a TPU this way, or what happens when the laptop sleeps.

Estimates, 6 × parameters × tokens, at 35–40% MFU:

| Run | Kaggle v5e-8 | Colab v5e-1 |
|---|---:|---:|
| 125M proxy × 2B tokens | under 1 h | 5–6 h |
| 500M × 20B (main run) | 26–30 h | 210–240 h |
| 1B | fits (128 GB) | does not fit (16 GB) |

**Decision (proposed):** Colab's one chip is an eighth of Kaggle's eight, so the 500M main run stays on Kaggle. Colab takes the work that is blocked by the queue now: the MaxText install, the speed test on one chip, the kill-and-resume drill and the short proxy runs. The queue costs less than it seems for the main run: the 20-hour weekly quota allows only about two 9-hour sessions a week anyway, so a wait of 1–3 days before each session loses little.

### 24 December 2026: TPU speed test on a free Colab v5e-1 (gate G1)

The free Colab TPU was granted on the second try, after about 20 minutes. The job `cloud/tpu_bench.py` ran for 622 seconds. The receipt hashes match for every output file except `logs/drill-killed.log`, which most likely grew after the receipt was written, because the orphaned child described below still held it open. MaxText 0.2.7 installed in 26 seconds. Its optional extra dependencies failed to install (the virtual environment had no pip), but training did not need them. The data was synthetic and the batch 16 rows of 2048 tokens per chip. The median is over steps 3 to 29.

| Size | TFLOP/s per chip | MFU (peak 197) | Tokens/s per chip |
|---|---:|---:|---:|
| 125M | 80.5 | 41% | 88,854 |
| 500M | 91.4 | 46% | 24,949 |

**Gate G1: passed.** 46% at 500M is above the 30% line, so the plan stands as written. On the Kaggle v5e-8 that is an estimated 22 hours for 500M × 20B tokens, if the eight chips scale as one. That is not yet measured.

Three problems were found:

- **The kill-and-resume drill failed.** Checkpoints were saved at steps 0 and 20 (17.7 GB in all, with the unfinished one of step 40). The resumed run could not open the TPU: "Device or resource busy". The bench killed only the MaxText parent; a forked child kept the TPU open. The fix kills the whole process group and waits for it to end, checked locally with a forked child. The drill must pass before the main run.
- **Goodput reporting.** MaxText tried to reach the Google Cloud metadata server and logged errors. The three goodput settings are now off.
- **The starting loss is far too high: 318 at step 0, against about 10.4 for a uniform guess over 32,768 tokens.** The likely cause is tied embeddings. MaxText starts the embedding at a standard deviation near 1, and with `normalize_embedding_logits` off, each logit is a sum over 1,280 widths. This must be fixed before the TPU proxies, for example by turning that setting on and adding the same logit scale to `StoryGPT`, or by a smaller embedding start. It does not touch the speed figures.

### 26 December 2026: Kaggle v5e-8 speed test, corpus builds and three fixes

**Kaggle TPU v5e-8 speed test** (`storygpt-v3-tpu-bench`, 673 seconds; all 8 receipt hashes match). The machine has 224 CPUs, 377 GB of memory and 8 chips. Synthetic data, 30 steps, median over steps 3 to 29:

| Size | Batch per chip | TFLOP/s per chip | MFU | Tokens/s, all 8 chips |
|---|---:|---:|---:|---:|
| 125M | 32 | 59.6 | 30% | 526,587 |
| 500M | 32 | 78.6 | 40% | 171,638 |
| 1B | 32 | out of memory (16.0 of 15.75 GB) | | |
| 1B | 16 | 88.7 | 45% | 106,839 |

At the measured 500M speed, 20B tokens take about 32 hours of TPU time. That is above the 26-hour figure in the plan and fits in about two weeks of quota. These runs used the old tied head; the untied head below adds the same compute per token, so the speed should hold. That is not yet measured.

**The drill failed again, for a second reason.** With checkpoints on, MaxText sets up JAX's distributed system and asks the Google Cloud metadata server for the TPU layout. Kaggle has no such server. Colab does, which is why the Colab drill got further. MaxText now runs with `skip_jax_distributed_system=true`, which suits one host. A drill-only rerun on Colab (`artifacts/storygpt-v2/colab-drill-1/`) carries all three fixes.

**Corpus builds.** Both CPU jobs wrote complete folders. Every file matches the manifest's SHA-256, checked after download.

| Phase | Tokens | Documents | Rows of 2049 | Padding | Build time |
|---|---:|---:|---:|---:|---:|
| smoke | 40.0M | 83,173 | 19,626 | 0.5% | 12 minutes |
| proxy | 600.0M | 1,002,521 | 295,301 | 0.8% | 47 minutes |

Every source reached its budget in its first epoch. The proxy validation set has 1,000 documents per source, 5,267 rows in all.

**But both sessions then hung until Kaggle stopped them at 12 hours**, so no receipt was written and Kaggle will not mount the output as a source. The build had finished; a thread left by the streaming library kept Python from exiting. A test reproduced the hang with a leftover thread. The command now exits as soon as the folder is written. The proxy build was rerun as `storygpt-v3-corpus-proxy-2`. A second version of `storygpt-v3-corpus-proxy-1` was pushed by mistake with the old code and will hang the same way; its output is not used.

**Document check.** One random validation document per source was decoded and read; each matched its source. Front matter such as illustration captions gets through in Gutenberg fiction. (A first reading also reported short Gutenberg documents; the entry below corrects it.)

**The 318 starting loss.** MaxText starts the token embedding at N(0, 1) (`models/models.py`). With tied embeddings, each token's own row then dominates its logits, so the untrained model predicts its input token. Dividing the logits by the square root of the width does not remove this: in a test it still began at twice the loss of a uniform guess. The 500M model now has its own output head, MaxText's default (`logits_via_embedding=false`), started at about 1/√width. That adds 41.9M parameters (579.4M in all) and no compute per token. A test shows the untied model starting within 1 nat of a uniform guess. `Config.tied` stays true by default, so the version 2 checkpoints still load.

### 26 December 2026: resume drill passed (Colab v5e-1)

The drill-only job (`artifacts/storygpt-v2/colab-drill-1/`) got a free Colab TPU on the first try and ran for 637 seconds; every receipt hash matches. It used the untied 500M model with all three fixes.

- **Starting loss: 10.909 at step 0**, against ln 32,768 + 0.5 ≈ 10.9 for random logits of spread 1. It fell to 8.55 by step 11 on synthetic data. The 318 problem is gone.
- **Speed: 92.8 TFLOP/s per chip, 47% MFU, 25,331 tokens/s per chip**, the same as the tied head's 46%.
- **Kill and resume: passed.** The run was killed at step 45 and resumed from the checkpoint of step 20. It then finished at step 59. The resumed losses at steps 21, 22 and 23 (4.780, 4.498, 4.224) equal those of the first run at the same steps. The checkpoint of step 40 was most likely still being written when the run was killed. Checkpoints take 18.75 GB for four of them, about 4.7 GB each.

Before the main run, a drill on the Kaggle v5e-8 itself is still needed, because the distributed-setup fix has only run on Colab.

### 26 December 2026: proxy corpus rebuilt, T4 sweep and Kaggle drill pushed

- **`storygpt-v3-corpus-proxy-2` completed** in 3,333 seconds, with receipt status complete and exit code 0. All 18 receipt hashes and all 16 manifest hashes match. The build is reproducible: its manifest (SHA-256 `5b0cbc8b…`), tokenizer and both shards are byte for byte those of the first build.
- **Correction: the "short Gutenberg documents" were a measuring mistake.** I had split the stream at END tokens. But a document longer than one 2,049-token row fills whole rows, and its end is packed into a later row behind other documents, so those ends looked like tiny documents. The real problem is the section length. A 1,500-word section is about 2,050 tokens at Gutenberg's 1.35–1.38 tokens per word, just over one row. That is why 18% of children's book sections and 41% of fiction sections spill into a second row, as do 4–7% of web documents. A spilled end starts its row mid-sentence and trains without its context. Sections are now cut at 1,200 words, about 1,650 tokens, with a test that the limit fits a row. The proxy corpus keeps the old cut; the full build will use the new one.
- **The T4 learning-rate sweep was pushed** as `storygpt-v3-rates-1` (peak 1e-3 and 2e-3) and `storygpt-v3-rates-2` (4e-3 and 8e-3), one rate per T4. All four arms use the same settings:
  - a 50M proxy: 12 layers × 512, 8 query and 2 key-value heads, hidden 1408, RoPE base 1e5, tied embeddings;
  - batch 64 rows (131k tokens), 2,300 steps (0.30B tokens) and 100 warmup steps, with a cosine schedule to a tenth of the peak;
  - an evaluation every 500 steps on the 5,267 proxy validation rows.
  Micro-batches are 4 rows, because the document mask with grouped-query heads may fall back to plain attention on a T4.
- **The Kaggle v5e-8 drill was pushed** as `storygpt-v3-tpu-drill`: 500M with the untied head, a 12-step speed check, then kill at step 45 and resume.

### 28 December 2026: T4 learning-rate sweep (plan step 5) and the Kaggle drill

**Kaggle v5e-8 drill: passed** (`storygpt-v3-tpu-drill`, 609 seconds, all 5 receipt hashes match). The 500M model with the untied head started at loss 10.896 and ran at 78.7 TFLOP/s per chip, 39.9% MFU and 21,461 tokens/s per chip, the same as the tied head. Killed at step 45, it resumed from the checkpoint of step 40 and finished at step 59. The resumed losses at steps 41 to 44 (7.905, 7.871, 7.838, 7.808) equal those of the first run. The distributed-setup fix works on Kaggle. Every rehearsal item the plan asks for before a main run has now passed on the machine the main run would use.

**Learning-rate sweep on a 50M proxy.** The four runs used the proxy corpus, the same seed and the same order of rows; only the peak rate differed. All jobs completed, and all 42 receipt hashes match. Every arm ran all 2,300 steps (298.9M tokens) with no skipped fp16 steps, peaking at 12.5 GB of the T4's 15 GB. Each took about 5.7 hours.

Mean validation loss (nats per token over the 13 proxy sources):

| Peak rate | Step 500 | 1000 | 1500 | 2000 | 2300 (final) |
|---:|---:|---:|---:|---:|---:|
| 1e-3 | 3.636 | 3.108 | 2.919 | 2.819 | 2.789 |
| **2e-3** | **3.566** | **3.099** | **2.902** | **2.793** | **2.760** |
| 4e-3 | 3.651 | 3.159 | 2.949 | 2.824 | 2.787 |
| 8e-3 | 3.955 | 3.291 | 3.045 | 2.895 | 2.848 |

- **2e-3 is best.** It has the lowest final loss on all 13 sources, and the lowest mean at every evaluation. A quadratic in log rate through 1e-3, 2e-3 and 4e-3 has its minimum at 2.03e-3. The curve is shallow: half and double the best rate both cost about 0.03 nats. 8e-3 costs 0.09.
- **How sure:** each rate ran once, so there is no measured seed noise. 2e-3 leads on every source at the end and on the mean throughout, but those are not independent checks, since all arms share the data order. The 0.03-nat margins are larger than the seed differences usual for runs of this size (an estimate, not measured here). The best rate lies between about 1.4e-3 and 2.8e-3.
- **Stability:** the gradient norm peaked during warmup (1.5–2.2) in every arm. All four show a jump in training loss at steps 1120 and 2180, on the same rows, so it comes from the data, not the rate.
- **Speed:** 15,971 and 15,445 tokens/s per T4 for rates-1, and 13,214 and 13,279 for rates-2. The difference is between the two Kaggle machines, not the rates.
- **What it means for 500M:** this is one point of the trend that plan step 5 fits. Larger models want lower rates, and the Step Law prior gives about 1.5e-3 for 500M. The proxy also differs from the main run: it uses PyTorch, fp16, tied embeddings and a cosine schedule, against MaxText, bf16, an untied head and WSD. So the 500M rate comes from the 125M TPU proxy and the short 500M checks, with this result as the small-model anchor.

### 28 December 2026: plan for the 125M TPU proxy and the Muon arm (not started)

The T4 sweep gives the 50M point. The 125M point and the Muon arm run on the TPU in MaxText, the trainer of the main run. Settings come from `base.yml` of MaxText 0.2.7.

1. **Data bridge.** MaxText cannot read our `.bin` rows yet. The plan is to write each document as one pre-tokenized record and let MaxText pack them:
   - Format: parquet for the Grain pipeline (`dataset_type=grain`, `grain_file_type=parquet`, `tokenize_train_data=false`, `packing=true`, `grain_packing_type=first_fit`). The fallback is Megatron mmap (`mmap_eod_id=3`, `reset_attention_mask=true`).
   - `use_stream_chunking=false` must be set. For pre-tokenized data it defaults to a continuous stream with attention across documents.
   - `add_bos=false` and `add_eos=false`, because our documents already carry STORY and END.
   - The column name and type that Grain expects must be read from MaxText's `input_pipeline` source before building.
   - Tests: on CPU, the records join back to the exact token stream of the shards. On the TPU, a short run on real data starts near 10.9 and falls.
2. **A larger ablation corpus.** 2B tokens at 125M would repeat the 600M proxy corpus 3.3 times. The plan is to build a 2B-token phase with the 1,200-word sections and the phase1 shares, on Kaggle CPU. That should take about 2.7 hours, scaled from the 47-minute proxy build (an estimate).
3. **125M proxy runs.**
   - The shape is `SHAPES["125m"]`: 16 × 768, 6 query and 2 key-value heads, hidden 2048, untied.
   - Batch 0.5M tokens, 2B tokens each, WSD with the decay over the last 20%. Evaluation uses MaxText's own (`eval_interval`, `eval_steps`) on the held-out files.
   - At the measured 526k tokens/s, one run takes about 1.1 TPU hours (an estimate).
   - Arms: AdamW at peak 1e-3, 2e-3 and 4e-3, then one Muon arm at the best of them.
4. **Muon.**
   - MaxText has it built in (`opt_type=muon`, `muon_type=optax_muon`). With `muon_consistent_rms=0.2`, its updates have the same scale as AdamW's, so the AdamW rate can be reused.
   - Which parameters stay on AdamW must be checked: embeddings, the output head and the norm gains.
   - Adopt Muon only if it beats AdamW by a clear margin at equal tokens. The plan's prior gain is 1.1× at 1B.
5. **Cost:** about 5 TPU hours for the four 125M arms, out of the approved 15. About 0.4 hours are used so far: two speed tests and a drill on Kaggle. The Colab runs are not counted.

### 28 December 2026: the ablation corpora and the MaxText data bridge

**Ablation corpora.** Four Kaggle CPU jobs were pushed on 28 December. Each is built with the frozen proxy tokenizer (`73945522…`, mounted from `storygpt-v3-corpus-proxy-2`) and the 1,200-word sections:

| Phase | Tokens | Story share |
|---|---:|---|
| `abl_s45` | 1.6B | the phase-1 shares: 42.5% narrative, 5% requests, 52.5% general |
| `abl_s30` | 1.6B | 30% narrative; the general share grows to 65% |
| `abl_s60` | 1.6B | 60% narrative; the general share shrinks to 35% |
| `abl_anneal` | 0.4B | the phase-2 (anneal) shares |

Each group keeps its inner proportions, and the request share stays at 5%. Every phase holds out the same 1,000 validation documents per source as the proxy corpus.

**Bridge.** MaxText 0.2.7 reads pre-tokenized parquet with `dataset_type=grain`, `grain_file_type=parquet` and `tokenize_train_data=false`, then packs records first-fit.
- `storygpt/maxtext_data.py` writes one record per document, in a seeded shuffle. MaxText's own shuffle covers only a window of 100 records.
- Records follow the trainer's rule: a document starts at each row start and after each END, and PAD is dropped.
- MaxText shifts targets left without regard to documents, and masks attention per record. So a document's END predicts the next record's first token from inside its own document, exactly as `summed_loss` does on our rows. The 50M T4 losses and the TPU losses therefore measure the same thing.
- MaxText always loads a tokenizer to learn the pad ID, so the job gives it ours (`tokenizer_type=huggingface`).

**Scoring.** `storygpt/jax_eval.py` scores restored MaxText weights per validation source in plain JAX. It is the reference decoder that the tests check against StoryGPT, and it needs no torch, which the TPU image lacks.

**Job.** `cloud/tpu_ablate.py` runs a list of arms:
- An arm marked "pick" competes on its mean per-source loss. Later arms can take the best pick's rate.
- An anneal arm starts from its parent's checkpoint at 80% of the steps, where the WSD decay starts, and decays on the anneal data.
- MoE arms are scored by MaxText's eval loss only.

The local suite has 404 tests, all passing. A Colab v5e-1 rehearsal on a 3,000-row slice of the proxy corpus comes before any Kaggle TPU push.

### 28 December 2026: ablation corpora complete, TPU session A queued

**Corpora.** All four jobs completed, and every receipt hash matches.

| Corpus | Manifest SHA-256 | Tokens | Documents | Build time |
|---|---|---:|---:|---:|
| `abl_s45` | `af27ebde…` | 1,600,004,178 | 2,763,498 | 90 min |
| `abl_s30` | `e0d39939…` | 1,600,003,260 | 2,560,187 | 88 min |
| `abl_s60` | `65e5ed57…` | 1,600,004,859 | 3,051,414 | 107 min |
| `abl_anneal` | `ac66ef44…` | 400,002,928 | 981,526 | 30 min |

- The realized shares equal the planned ones to three decimals. No source ran out or repeated.
- Padding is 0.5–0.7% of rows, down from 0.84% with the old 1,500-word cut.
- All four use the frozen tokenizer `73945522…`.
- The three story-share corpora have byte-identical validation files, so their per-source losses compare directly.
- One decoded document per sampled source read as clean text.

**Rehearsal moved to Kaggle.**
- The Colab v5e-1 rehearsal failed in 15 seconds, because Colab's `/kaggle/input` is read-only. After the fix, Colab had no free TPU in four tries over an hour.
- A single chip would also miss eight-chip problems, such as restoring sharded weights.
- So each Kaggle session now starts with short smoke arms of 20–40 steps. Each smoke arm checks:
  - exit 0;
  - a start loss between 10 and 11.5;
  - a loss that falls by more than 1;
  - a saved checkpoint and eval lines;
  - a per-source score for dense arms;
  - for a branch, a resume right after the branch step.
- A failing smoke arm stops the session within about half an hour.

**Session A** (`storygpt-v3-tpu-ablate-a`, queued 28 December, about 7.5 TPU hours estimated) runs on the 125M shape, with 2,861 steps of 0.5M tokens (1.5B tokens) per arm:
1. smoke arms for AdamW, the anneal branch and Muon;
2. AdamW at peak rates 1e-3, 2e-3 and 4e-3 on `abl_s45`, competing as picks;
3. Muon at the best rate;
4. `abl_s30` and `abl_s60` at the best rate;
5. the anneal branch of the best arm.

**Session B** (`storygpt-v3-tpu-ablate-b`, rendered, about 6 TPU hours estimated) waits, because Kaggle refused it: "Maximum batch TPU session count of 1 reached". It runs:
1. smoke arms for MoE and 500M;
2. `wide` and `moe` at 2e-3, each on 1.5B tokens of `abl_s45`;
3. 500M at 1e-3, 1.5e-3 and 2e-3, each on 0.4B tokens.

**Budget.** About 13.5 of the approved 15 TPU hours for both sessions, with 0.36 used before.
