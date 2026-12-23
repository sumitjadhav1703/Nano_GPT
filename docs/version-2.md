# Version 2: a modern story model, trained from scratch

Version 2 takes an English request and writes a complete 100–200 word story. It replaces the version 1 model, tokenizer, data and training recipe. [Version 1](version-1.md) explains why. The [story quality research](research/story-quality-research.md) has the evidence behind the change of direction.

## Task list

| Step | State |
|---|---|
| 1. Document version 1 | Done |
| 2. Write `storygpt/`: model, trainer, generation, tokenizer, requests, data | Done |
| 3. Hard tests | Done |
| 4. Plant bugs to prove the tests catch them | Done |
| 5. Build and verify the data on Kaggle CPU | Done |
| 6. Rehearse on two T4s: cloud tests, speed, kill and resume, learning rate | Done |
| 7. One 8.5-hour training run | Done in 7.95 hours |
| 8. Blind review on the 60 development requests | Done: 2 of 60 passed, below the milestone of 30 |
| 9. Request-following fine-tunes, copying test, ready-made SmolLM2 | Done: at most 3 of 60 passed |
| 10. [Research and new plan](research/improvement-research.md): fresh test set, size ladder, varied data, LoRA, DPO | Fresh test set, size ladder, helper trials, 32B and 2507 tests done. Student training stopped: no free helper writes true enough data ([decision](research/next-steps.md)) |

The long run starts only after steps 3 to 6 pass. Merging to `main`, changing the public demo, opening the 120 sealed requests and starting a second long run each need Sumit's approval.

## Decisions

| Choice | Decision | Evidence |
|---|---|---|
| Size | 33,238,784 parameters: width 512, 10 layers, 8 heads, SwiGLU hidden 1,344, context 512 | Published coherence is 75.0 at 5M, 77.0 at 11M, 85.5 at 30M and 85.7 at 35M ([SimpleStories](https://huggingface.co/SimpleStories/SimpleStories-1.25M)) |
| Design | Pre-norm RMSNorm, RoPE, SwiGLU, QK-norm, tied embeddings, no bias, no dropout | The Qwen3 design, which gives an official implementation to test against |
| Attention | `scaled_dot_product_attention(is_causal=True)` | PyTorch's FlashAttention kernel needs compute capability 8.0 and a T4 has 7.5, so PyTorch uses its memory-efficient kernel. This changes speed, not quality |
| Tokenizer | Cased byte-level BPE with 4,096 entries | All 256 bytes are in the vocabulary, so every input can be encoded |
| Optimizer | AdamW, betas 0.9 and 0.95, weight decay 0.1 on matrices, clip 1.0, warmup then cosine decay | A 42M model used this recipe on one free T4 ([report](https://github.com/priyanshusharan-cmd/babygpt/blob/HEAD/reports/babygpt_42m.md)). Our rehearsal picks the peak rate |
| Data | TinyStories V2 (GPT-4 only) with summaries, plus about 15% SimpleStories | The older TinyStories file mixes in GPT-3.5 stories that its card calls lesser quality |

Skipped: Muon, multi-token prediction, grouped-query attention and value embeddings. None has solid evidence of a gain at this size and training length.

## Contracts

### Tokens and rows

| ID | Token |
|---:|---|
| 0 | `<\|pad\|>` |
| 1 | `<\|request\|>` |
| 2 | `<\|story\|>` |
| 3 | `<\|end\|>` |

- With a request, a document is `1 request 2 story 3`. Without one, it is `2 story 3`.
- The user's text is always encoded as plain text. It can never produce IDs 0 to 3.
- A row holds 513 `uint16` tokens. Whole documents are packed into it and the tail is filled with 0. A document is never split.
- Inputs are `row[:-1]` and targets are `row[1:]`. Targets equal to 0 are ignored. Every other target counts, including request tokens.

### Data folder

```text
manifest.json          schema "storygpt-data-v1", sources, revisions, counts, SHA-256 of every file
tokenizer.json         Hugging Face tokenizers format
train-0.bin ...        one file per pass, each with new requests, names and order
val-tiny.bin           packed validation rows per source
val-simple.bin
val-tiny.jsonl         request, story and claims for each validation document
val-simple.jsonl
```

`manifest["files"][name]` has `sha256`, and for `.bin` files also `rows`, `target_tokens` and `text_bytes`. The trainer checks every hash before the first step.

### Python interfaces

```python
# storygpt/model.py
Config(vocab_size=4096, context=512, width=512, layers=10, heads=8, hidden=1344,
       rope_theta=10000.0, norm_eps=1e-6)            # frozen dataclass
StoryGPT(config).forward(tokens, cache=None)         # logits, shape (batch, length, vocab)
summed_loss(model, rows)                             # (sum of cross entropy, number of targets)

# storygpt/tokenizer.py
PAD, REQUEST, STORY, END = 0, 1, 2, 3
train_tokenizer(texts, vocab_size=4096); StoryTokenizer.load(path); .save(path)
.encode(text) -> list[int]; .decode(ids) -> str
.document(story, request=None) -> list[int]; .prompt(request=None) -> list[int]

# storygpt/requests.py
build_example(story, rng, summary=None, held_out=False) -> Example(request, story, claims)
swap_name(text, old, new) -> str

# storygpt/generate.py
Sampler(temperature=0.8, top_p=0.95)
generate(model, tokenizer, request, sampler, seed, samples=1, max_new_tokens=400) -> list[Generation]
Generation(text, tokens, stop_reason)                # stop_reason is "end" or "length"
```

## Rules

- Optimizer steps run only on free cloud CUDA GPUs, including in tests. Gradient-only checks may run on the Mac.
- The trainer exits before doing anything when CUDA is missing.
- Version 1 code, weights and the five lecture files stay as they are.
- Data, weights, sealed requests, the embargo and answer keys stay private under `artifacts/`.

## Run record

No long run has started.

### GPU tests 1, 20 December 2026

Job [`storygpt-v2-gpu-tests`](https://www.kaggle.com/code/sumit1703/storygpt-v2-gpu-tests), two T4s, 406 seconds. All 10 tests passed: learning one batch, fp16 overflow recovery, fp16 and compiled agreement with fp32, two GPUs against one, stop and resume, kill during a checkpoint write, a damaged checkpoint, the wall clock, SIGTERM, and an abort that ends both ranks.

### Independent hard testing, 20 December 2026

A tester who wrote none of the code added 18 tests. Each one failed on a deliberately broken version first. The tester decoded 7,945,494 packed documents and judged 650,537 requests with a separate checker: no false length, paragraph count, quoted word or exact count. Four bugs were found and fixed:

| Bug | Effect | Fix |
|---|---|---|
| A stuck GPU monitor raised an error | A finished run could lose its receipt and output | Kill the monitor and go on |
| No time limit around the trainer | A hang would run until Kaggle's timeout | Every arm needs `wall-seconds`, and a stuck arm is stopped and killed |
| Curly quotes and accents reached the model unchanged | The model never saw those tokens in training | `generate` cleans requests the same way as the training data |
| The request reader turned "no less than 150" and "do not use" around | Retries would reject good stories | Rewritten reader. It wrongly rejects 3 of 52,484 true training pairs, plus 6 stories that really are repetitive |

### Planted bugs, 20 December 2026

A third agent planted bugs one at a time without looking at the tests first.

| Planted by hand | Planted | Caught by the earlier tests | Caught now |
|---|---:|---:|---:|
| Critical | 70 | 55 | 70 |
| Normal | 36 | 29 | 36 |

The weak places were the weight update, the cloud scripts and parts of the data build. `tests/test_v2_planted.py` closes them with 32 tests. Automatic mutation of six files caught 341 of 484 sampled changes before and 400 after. The agent read the 143 survivors: about 83 change nothing that matters, and 59 of the 60 real gaps are now closed. The last one miscounts a statistic.

Four more small bugs were noticed. Three are fixed: "1,000 words" read as "000 words", an acute accent used as an apostrophe, and missing time limits in the rehearsal. One stays: a story that starts "There was a dog. His name was Rex." loses the description in its request, which stays true.

### Rehearsal 1, 20 December 2026

Job [`storygpt-v2-rehearsal`](https://www.kaggle.com/code/sumit1703/storygpt-v2-rehearsal), two T4s, 1,715 seconds, real data and the real model.

| Measurement | Result |
|---|---:|
| GPU tests | 10 of 10 passed |
| Speed, 64 rows per forward pass | 99,509 target tokens per second |
| Speed, 32 rows per forward pass | 99,338 target tokens per second |
| Peak memory, 64 rows | 9.0 GB of 15 GB |
| Highest temperature | 83 °C |

The kill drill stopped a run at step 250 and resumed it from step 237. It missed its first limit of 0.02 with a loss gap of 0.0207. That gap came at steps 51 to 100, before the kill: two equal runs on a T4 drift apart by rounding. After the resume the largest gap was 0.0139. The drill now compares the two, and the GPU tests prove exact resume in deterministic mode.

### Planted bugs on the GPU, 20 December 2026

Job [`storygpt-v2-planted`](https://www.kaggle.com/code/sumit1703/storygpt-v2-planted) ran the GPU tests against 8 planted bugs. Seven were caught, including training without gradient exchange between the GPUs. The eighth replaces the hard exit after an error with a normal one. The tests show that both ranks still stop with an error, so it does no harm here.

### Blind review 1, 21 December 2026

**2 of 60 development requests passed. The first milestone is 30.** The single-attempt result and the result with up to 8 attempts are the same.

Job [`storygpt-v2-stories`](https://www.kaggle.com/code/sumit1703/storygpt-v2-stories) first compared four temperatures at top-p 0.95 on 200 validation requests with 8 attempts each. Automatic passes were 151 at 0.6, **159 at 0.7**, 146 at 0.8 and 151 at 1.0. It then wrote the development stories at 0.7.

| Measure, single attempt, of 60 | Result |
|---|---:|
| Finished, and 100 to 200 words | 60 |
| Automatic checks passed | 46 |
| Full adherence, reviewer A / B | 5 / 5 |
| Full resolution, reviewer A / B | 13 / 11 |
| Full pass from both reviewers | 2 |
| Severe repetition | 2 |

Two separate reviewers scored 77 shuffled items: 60 single attempts, 2 stories where a retry was chosen, and 15 real validation stories. Both passed 12 of the 15 real stories, so the review can recognise a good story. They agreed on the pass decision for 76 of 77 items. Both reviewers are the same kind of AI model, so their agreement is weaker evidence than two people would give. The scores were frozen before the key was opened.

| File | SHA-256 |
|---|---|
| `scores-a.csv` | `dbb4b5373cf55734e671aa65d265e98ad9279740162176d7998faaf9f2bd9bec` |
| `scores-b.csv` | `8794a475a5efaa8c99fe1ac2db0c0cf1f5e5343cb50bcebde7ee13011a1ec8ef` |

**Main failure:** the model writes fluent stories on the topic but drops what the request asks to happen. Checks for a hidden bug found none:

- In 1,500 sampled rows per pass, about 2,600 requests each, requests share 46% of their content words with their own story and 7% with another story, in all five passes.
- Cached generation matches full scoring within 0.00002.
- On 40 validation stories per group, the right request lowers the TinyStories loss from 0.928 to 0.783 nats per token for plots, but only from 0.976 to 0.953 for required words.

### Varied open data and blind review 8, 23 December 2026

**Result: no gain.** Training the 33M model on 9,075 varied request, plan and story pairs did not make it follow open requests better.

**Data.**
- Two helper jobs, `storygpt-v2-open-big-1` (full specs) and `-open-big-2` (simple specs), ran Qwen3-14B-AWQ for 2.5 hours each.
  - They kept 3,925 of 6,956 and 4,164 of 7,000 tasks.
  - Version 1 of open-big-1 failed at the vLLM install, which passed 2,400 s. `install_engine` in `cloud/common.py` now retries three times, 900 s each. Version 2 installed in 76 s.
- With the earlier open trials, the job had 9,083 kept pairs. The leak check dropped 8: 7 close to a fresh dev request and 1 to the old development set. None was close to the 120 sealed requests.
- `storygpt/finetune.py` now accepts open answers.
- `storygpt-v2-finetune-data-4` built two sets on Kaggle CPU in 669 s: `open-story` (179,796 rows) and `open-plan` (227,048 rows). It kept the old helper data, so each pass holds about 16,000 helper stories against 6,974 before.

**Training.**
- `storygpt-v2-open-tune` started from the finished long-run model, as `small-test-1` did, with peak rate 2e-4 and one T4 for each arm.
  - open-story: 2,809 steps in 1,489 s. open-plan: 3,547 steps in 2,148 s.
- Both completed, and the receipt matched.
- `model-last.pt` sha256: open-story `1b5667f5…`, open-plan `7a502f3a…`.

**Review 8.**
- Guidance was chosen by the code checks on the tuning requests' own seeds: 1.0 for open-story and 1.25 for open-plan. The baseline is the small-test story arm at 1.25, trained on the old helper data only.
- Two new reviewers scored 192 shuffled items, the review 3 rubric, and agreed on 191.
- `blind.csv` `e61b9b0b…`; scores-o `378a66b5…`; scores-p `0934792c…`. The hashes were frozen before the key was opened.

| Model | Code checks, 60 tuning | Strict pass | 95% range |
|---|---:|---:|---|
| Small-test story arm, old data | 39 | 4 of 60 | 3–16% |
| Open data, story only | 39 | 2 of 60 | 1–11% |
| Open data, plan then story | 43 | 2 of 60 | 1–11% |
| Real stories | | 11 of 12 | 65–99% |

Paired tests: old against open-story, 2 gained and 4 lost (p = 0.69). Old against open-plan, 1 gained and 3 lost (p = 0.63).

**Code checks on the 200 fresh dev requests**, one story each with the same guidance: old story arm 152, open-story 155 and open-plan 154 passed. Paired: open-story gained 10 and lost 7 (p = 0.63); open-plan gained 10 and lost 8 (p = 0.81). There is no difference on the checkable demands either.

**What the reviewers saw:**
- Required objects swapped: a tambourine became a camera, a skunk a snail, a moose a machine.
- Plot rules dropped.
- Names that drift or are shared by two characters, and roles that swap.
- A few stories that fall into gibberish.

These are the same faults as in reviews 3 and 5.

**Decision.** More varied requests do not help at 33M parameters. The model has learned the style but cannot hold a premise, keep names straight or copy a rare word. This agrees with the small test, where it passed 7 of 40 on requests of its trained kind while its helper passed 36 of 40. The remaining lever for our own model is size, a model of about 90M trained from scratch, which needs Sumit's approval.

### 2507 models and blind review 7, 22 December 2026

`storygpt-v2-ladder-2507` ran Qwen3-4B-Instruct-2507 (revision `cdbee75f`) on one T4 and Qwen3-30B-A3B-Instruct-2507-AWQ (`ELVISIO`, revision `9f41ff70`) across both, untouched, four tries each on the 60 tuning and 200 dev requests.
- Version 1 failed when `pip install vllm==0.32.0` passed the 1,200 s limit. Past installs took 61 to 666 s, and the limit is now 2,400 s.
- Version 2 completed in 1,373 s with the install taking 138 s, and its hashes matched.
- Output sha256: `3dcc361a…`, `bb361d67…`, `e66145f5…`.

| Model | Code checks, tuning, first try / best of 4 | Dev, first try / best of 4 |
|---|---|---|
| Qwen3-4B | 46 / 52 of 60 | 162 / 175 of 200 |
| Qwen3-14B-AWQ | 49 / 55 | 149 / 175 |
| Qwen3-4B-Instruct-2507 | 48 / 52 | 140 / 174 |
| Qwen3-30B-A3B-Instruct-2507 | 41 / 52 | 141 / 171 |

**Blind review 7** had two new reviewers and the review 6 prompt and rubric. They scored the first tries of all four models on the 60 tuning requests, plus the 12 real stories of review 6.
- `blind.csv` `37b6a584…`; scores-m `59653fe6…`; scores-n `8cba2dd8…`. The hashes were frozen before the key was opened.
- The reviewers agreed on pass or fail for 227 of 252 items.

| Model | Strict pass (both reviewers, code checks) | 95% range |
|---|---:|---|
| Qwen3-14B-AWQ | **38 of 60** | 51–74% |
| Qwen3-30B-A3B-Instruct-2507 | 26 of 60 | 32–56% |
| Qwen3-4B | 21 of 60 | 24–48% |
| Qwen3-4B-Instruct-2507 | 19 of 60 | 21–44% |
| Real stories | 9 of 12 | 47–91% |

Paired tests:
- The 14B beats the 30B-A3B-2507 (16 against 4, p = 0.012) and the 4B-2507 (24 against 5, p < 0.001).
- The 4B-2507 does not beat the old 4B (10 against 12, p = 0.83).

So the large Creative Writing and WritingBench gains on Qwen's model cards do not show up on our strict request-following review. Review 6 had found the same order: the 14B passed 37 of 60 and the 4B 24 of 60.

**Decision.** The untouched Qwen3-14B-AWQ stays the best model we can run for free. It passes 38 of 60, above the first milestone of 30, on a single try. The 2507 models are not used.

### Qwen3-32B as helper and judge, 22 December 2026

Both jobs ran Qwen3-32B-AWQ (revision `0499c3ac`) across both T4s with tensor parallelism. Both completed and their receipt hashes matched.

- **Writer** (`storygpt-v2-open-32b`, 2,465 s). It wrote for the same 300 simple specs as the 14B (`open-2000` to `open-2299`).
  - The 32B kept 216 of 300 after the code checks. The 14B kept 175 of 300.
  - One reader agent blind-read 50 specs kept by both models, with the two stories of each spec mixed among 100 items. It used the same prompt as the earlier pair readers. Fully true: **32B 14 of 50, 14B 10 of 50**.
  - Paired: 4 specs were true from both models, 10 only from the 32B and 6 only from the 14B. A sign test gives p of about 0.45, so the difference is within chance.
  - The faults were the same as before: missed premises or twists, contradictions, broken world logic and events with no cause.
  - Output sha256 `a1a68774…`; verdicts `34893723…`.
- **Judge** (`storygpt-v2-judge-32b`, 1,695 s). The 32B judged, with thinking (median 360 words), the 300 pairs that readers had already labelled, 96 of them true.
  - It passed 256: 90 true and 166 untrue. Precision 0.35 against a base rate of 0.32; recall 0.94.
  - On the 100 simple pairs: precision 0.44 against a base rate of 0.38.
  - It hardly beats passing everything, so it cannot filter data. Output sha256 `cf55a815…`.

**Decision.** The 32B is not enough better than the 14B to justify its slower speed. Neither model can judge plot logic. This matches the research in [free teachers and judges](research/notes/free-teachers-and-judges.md): a judge is only as good as its own writing.

### Judge test, simple specs and Qwen3 thinking, 22 December 2026

**Result: the helper cannot judge stories, and simple specs only raise true pairs to 38 of 100. The 95-of-100 gate is out of reach with this helper, so the big data job was not started.**

- **Judge test** (`storygpt-v2-judge-test` v2): Qwen3-14B-AWQ with thinking and a five-point checklist judged the 200 pairs the readers had scored.
  - It passed 175. Only 50 of those were true by the reader, so its precision is 29%, the same as the share of true pairs.
  - Version 1 of this job carried the ladder requests by mistake, so it wrote 260 stories with thinking instead of judging. Copying a job folder must also change its `private` files.
- **Simple specs** (`storygpt-v2-open-simple`, commit `7f0dc7e`): one thing, no set place, at most one word demand.
  - 353 of 600 kept by code; none close to a test request.
  - One reader found 38 of 100 kept pairs fully true. The main faults: events with no cause, demands ignored or reversed (trouble grows twice, not three times), and contradictions.
- **Qwen3 thinking, code checks on first tries:**

  | Model | Tuning, thinking off | Tuning, thinking on | Dev, thinking off | Dev, thinking on |
  |---|---:|---:|---:|---:|
  | 1.7B | 46 of 60 | 42 | 151 of 200 | 137 |
  | 4B | 46 of 60 | 50 | 162 of 200 | 161 |
  | 14B | 49 of 60 | 49 | 149 of 200 | 153 |

  - Thinking was short, a median of about 210 to 260 words, and gave no clear gain on the code checks, so no blind review was run.
  - Job `storygpt-v2-ladder-think` carried all 260 requests, not only the 60 tuning ones.

### Open helper trials 2 and 3, thinking, and reading, 22 December 2026

**Result: the helper's pairs are not true enough to train on. Thinking did not fix them, and the big data job was not started.**

| Job | Change | Kept by code | Read fully true |
|---|---|---:|---:|
| `storygpt-v2-open-trial` v2 | Length target and each demand as a rule | 121 of 600 | 31 of 100 |
| `storygpt-v2-open-trial` v3 | Sentence count, longer who-is-who line | 348 of 600 | 12 of 50 |
| `storygpt-v2-open-think` v1 | The same as v3, with the helper thinking | 77 of 200 | 15 of 50 |

- All three jobs exited with code 0, and their files match the receipts. None of the kept requests comes close to a test request.
- Each reading was done by one independent agent, which judged the request, plot rule, demands, logic and form.
- The v3 and thinking pairs were read blind, mixed together, on the same 50 specs. 11 were true only with thinking and 8 only without, which is within chance. Thinking used about 650 tokens per task and was about 3 times slower.
- The helper's own yes/no fit and logic checks did not tell true from untrue (AUC 0.52 and 0.60 on the 100 v2 pairs).
- The main faults were contradictions and impossible events, plot rules missed or reversed, and endings that do not follow. Pairs with a set place did worst: 7 of 42 true in v2.
- Next tests: a checklist judge with thinking on the 200 read pairs (`storygpt-v2-judge-test`), and simple specs with one thing, no place and at most one word demand (`storygpt-v2-open-simple`, commit `7f0dc7e`).

### Size ladder and blind review 6, 22 December 2026

**Result: quality rises steeply with size, and no Qwen3 small enough for the free demo passes many requests untouched.** None of these models was trained by us. They are untouched Qwen3 models (Apache 2.0, thinking off), so **they are not trained from scratch**.

Job `storygpt-v2-ladder` wrote 4 stories for each of the 60 tuning and 200 dev requests on two T4s in 1,177 s. All 4 models exited with code 0, and every file matches the receipt. The pinned revisions are in `artifacts/storygpt-v2/ladder-1/job.json`.

Code checks for word count, required words, exact counts and paragraphs:

| Model | Tuning, first try | Tuning, best of 4 | Dev, first try | Dev, best of 4 |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 17 of 60 | 31 | 15 of 200 | 40 |
| Qwen3-1.7B | 46 of 60 | 53 | 151 of 200 | 172 |
| Qwen3-4B | 46 of 60 | 52 | 162 of 200 | 175 |
| Qwen3-14B-AWQ (the helper) | 49 of 60 | 55 | 149 of 200 | 175 |

Blind review 6 (`artifacts/storygpt-v2/review6.py`) mixed each model's first story for the 60 tuning requests with 12 real stories. Two new reviewers, K and L, scored all 252 items. Their scores were frozen before the key was opened:

| File | SHA-256 |
|---|---|
| `blind.csv` | `03c7b3d471ebe0b3e0328c4b9cd7a2e2e6fef8aa245887a5056d32b0fcb7ce96` |
| `scores-k.csv` | `902b33925345b967ecb4e9d5d5e8d738a3b16766739da6a0c963b97cad830b33` |
| `scores-l.csv` | `2bd30b6ec784d5d69bec3964feeb3da4792f23bbadf6800c58ce1d1dbd58bbed` |

A strict pass needs both reviewers and the code checks.

| Model | Strict pass | 95% range | Both reviewers | Adherence 2 (K, L) | Resolution 2 (K, L) |
|---|---:|---|---:|---|---|
| Qwen3-0.6B | 0 of 60 | 0–6% | 0 | 15, 14 | 0, 0 |
| Qwen3-1.7B | 8 of 60 | 7–24% | 11 | 32, 32 | 14, 16 |
| Qwen3-4B | 24 of 60 | 29–53% | 29 | 45, 46 | 37, 43 |
| Qwen3-14B-AWQ | 37 of 60 | 49–73% | 41 | 50, 50 | 47, 50 |
| Real stories | 9 of 12 | 47–91% | 9 | 11, 11 | 10, 9 |

- The reviewers agreed on pass or fail for 234 of 252 items. Paired tests: 1.7B beats 0.6B (8 gained, 0 lost), 4B beats 1.7B (18 to 2), 14B beats 4B (16 to 3).
- These reviewers were stricter than earlier ones: titles, preambles and notes after the story cap resolution at 1, and they counted word forms ("snapped" for "snap"). Real stories passed 9 of 12, against 11 of 12 in review 5.
- **Choosing the student.** The rule was the smallest Qwen3 within 5 passes of the next size up, and no size meets it. The 4B is the best size that can be fine-tuned on a T4; the 1.7B is the largest that fits the free demo's 2.7 GB of memory once quantized. Both get the same LoRA fine-tune after 26 December, and the dev results decide.
- **The helper passed 37 of 60 (62%), under the 70% gate.** So its prompt was fixed before generating data. Its faults were wrong word or paragraph counts (7), texts that were not stories or ended on a moral (6), copying the request, a preamble or an emoji (4), and plot rules only half followed (4). The data job's checks refuse most of these, and the open-task prompt now repeats every demand as a rule.

### Open helper trial 1, 22 December 2026

Job `storygpt-v2-open-trial` (version 1) ran 600 open tasks on two T4s in 750 s. **Only 27 of 600 answers were kept.** 488 of the refused stories were shorter than the asked length, and 56 missed a word count or a paragraph count. The prompt now asks for a length inside the range, repeats each demand as its own rule, and adds the style rules of the earlier helper prompt (commit `df57fc7`). None of the 27 requests comes close to a test request (`request_leaks.py`, which now also checks the fresh dev suite).

### Ready-made models and copying test, 22 December 2026

**Result: both gates failed, so the plan stopped before writing more helper stories.** The ready-made model needed 9 of 60 and passed 1. The copying model passed 3, the same as the story-only model.

The ready-made models are SmolLM2-135M-Instruct and SmolLM2-360M-Instruct (Apache 2.0, pinned revisions and hashes in `artifacts/storygpt-v2/ready-test-1/job.json`). **They were not trained from scratch.** Job `storygpt-v2-ready-test` fine-tuned each on one T4 for 1,274 steps, which is 3 passes over 6,974 helper stories with code-made requests, learning only the story (`storygpt/ready.py`). Held-out story loss fell to 1.340 (135M) and from 1.642 to 1.177 (360M). Both exited with code 0, and all 15 files match the receipt.

Job `storygpt-v2-copy-test` repeated the story-only small test with one change: code swapped names and nouns for invented words, the same way in the request and its story (`storygpt/copying.py`), in half or all of the new stories. Old-data validation loss stayed at 1.3327 (half) and 1.3319 (all), below the 1.36 limit. All 17 files match the receipt.

| Copying, from `artifacts/storygpt-v2/copying.py` | Story only | Copy half | Copy all |
|---|---:|---:|---:|
| Invented words, rest of word | 0.14 | 0.76 | 0.77 |
| Unusual real words, rest of word | 0.88 | 1.00 | 1.00 |
| Rare requested words that reach the story | 12 of 27 | 15 of 27 | not written |

So the swaps taught the model to copy a word once it has started it. That met the 0.5 target, but rare requested words still reached only 56% of stories, short of the 70% target.

Two new reviewers scored 252 shuffled items and agreed on 245. The 12 real stories passed 11, so the reviewers were not too harsh. A pass needs both reviewers and the automatic checks.

| Source | Automatic checks | Pass | Full adherence, I / J | Full resolution, I / J |
|---|---:|---:|---:|---:|
| Real validation stories | – | 11 of 12 | 11 / 11 | 11 / 11 |
| SmolLM2-360M, untouched | 12 of 60 | 1 of 60 | 14 / 11 | 4 / 2 |
| SmolLM2-135M, fine-tuned | 45 of 60 | 1 of 60 | 4 / 5 | 4 / 1 |
| SmolLM2-360M, fine-tuned | 44 of 60 | 1 of 60 | 14 / 12 | 13 / 8 |
| Own model, copy half | 46 of 60 | 3 of 60 | 11 / 6 | 15 / 9 |

What the reviewers saw most:

- A required plot turn, word count or paragraph count is missing.
- The premise is swapped. A named child becomes the piglet, or a bottle replaces the typewriter.
- The untouched 360M writes about 280 words and is cut off.

Fine-tuning fixed length, but not plots or details. The fine-tuned models also lost some requested words that the untouched 360M kept, such as "wobble", "clue" and "typewriter".

Scores are frozen in `artifacts/storygpt-v2/review-5/frozen.sha256`. About 11.4 GPU hours were left afterwards, until the reset on 26 December.

### Small training test, 22 December 2026

**Result: the gate failed.** It needed 9 of 60 and a clear gain. No main fine-tune ran.

Job `storygpt-v2-small-test`, one T4 per arm, 0.34 GPU hours, starting from the finished model at a peak rate of 2e-4. Both arms finished with exit code 0, and all 17 files match the receipt. The review uses `model-last.pt`. Mean validation loss on the old data rose from 1.3068 to 1.3317 (story) and 1.3318 (plan).

Guidance was chosen by automatic checks on the requests' own seeds: 1.25 for both arms, 1.5 for the current model. The review used other seeds. Two new reviewers scored 192 shuffled items and agreed on 190. A pass needs both reviewers and the automatic checks.

| Source | Pass | Full adherence, E / F | Full resolution, E / F |
|---|---:|---:|---:|
| Real validation stories | 12 of 12 | 12 / 12 | 12 / 12 |
| Current model | 2 of 60 | 14 / 10 | 7 / 6 |
| Story only | 3 of 60 | 12 / 10 | 15 / 10 |
| Plan, then story | 2 of 60 | 9 / 9 | 9 / 9 |

#### Why it failed

These checks used only the CPU and no training.

**1. The training data is good. The writing is not.** Two more reviewers scored 160 items for 40 held-out requests of the trained kind and agreed on 157. Automatic checks are not part of these numbers.

| Source | Both reviewers pass | 95% range |
|---|---:|---:|
| The helper's own stories | 36 of 40 | 77–96% |
| Story only | 7 of 40 | 9–32% |
| Plan, then story | 4 of 40 | 4–23% |
| Plan arm with the helper's plan | 7 of 40 | 9–32% |

A ready-made plan does not clearly help, so planning is not the main problem.

**2. The model can hardly copy an unfamiliar word.** It was given a request about a word and the first piece of that word in the story. The table shows the mean probability of the remaining pieces.

| Words | Current | Story | Plan |
|---|---:|---:|---:|
| 6 invented words, such as "mopkin" | 0.07 | 0.14 | 0.12 |
| 9 unusual words with several pieces | 0.81 | 0.88 | 0.83 |

In the review, quoted words and names from the request that are common in training reached 22 of 24 stories. Rarer ones reached 33 of 81. A skunk became a snail and a tambourine became a microphone. The likely reason is that the training stories reuse a small set of names and nouns, so the model never had to learn copying. That reason is not tested yet.

**3. Open requests are harder still.** The story arm passed 7 of 40 on the trained kind and 3 of 60 on the tuning requests. The first number leaves out the automatic checks, so the gap is partly a different rule.

| Frozen file | SHA-256 |
|---|---|
| `review-3/scores-e.csv` | `2ccc5e889a9c96083a36f762cdf101e8adb5ca6b3f0cf933e5475724a2cc68a9` |
| `review-3/scores-f.csv` | `58e1664a6f54399518ba0c48cb034d4f1c181356455642b7ec2f7433e5649a8e` |
| `review-4/scores-g.csv` | `4829a10502d9686379d75dfd814498b867954e91d85644d85dffdf86b12a2291` |
| `review-4/scores-h.csv` | `cd9ac6affeb2009166cbb89bebf517ab2afd676e084282ebbd7dd2eb8272753f` |

All reviewers are the same kind of AI model, so the limits of review 1 apply.

### Fine-tuning data 1, 22 December 2026

Version 4 of `storygpt-v2-teacher` finished all 8,000 tasks in 10,767 seconds. The CPU job `storygpt-v2-finetune-data` then built both forms. Every file matches its receipt.

| Item | Value |
|---|---:|
| Usable stories: new / ours | 3,104 / 3,870 |
| Left out: too close to a test request | 18 |
| Left out: length, form or request | 1,008 |
| Exact-word stories per pass | 7,000 |
| Passes, each with fresh wording | 8 |
| Share of old rows | 50% |
| Target tokens, story form / plan form | 49,789,444 / 54,212,159 |

All 30 pairs in a new random sample were true. The leak check found 232 of 240 planted near-copies of the test requests, so it can miss a few.

| Form | Manifest SHA-256 |
|---|---|
| Story | `753e8dcaa3386b8a775ee5f1299dc7fa6bcf1e16812f7f436fe9c5d3beb2673e` |
| Plan | `2ada5b6a1927a4c7163b67e47a941db8b43fc3af1b5edaa85a0744ad3b3ba880` |

### Helper trials, 21 December 2026

A larger open model writes and describes stories for the fine-tuning data. All trials are versions of the private job `storygpt-v2-teacher`.

| Trial | Result |
|---|---|
| `teacher-1`: Qwen3-4B and 8B, vLLM 0.10.2 | Killed at the time limit after 512 of 1,209 tasks per model. About 24 written tokens per second. 1 of 125 new stories usable per model |
| `teacher-3`: Qwen3-8B-AWQ, vLLM 0.32.0 | 174 tokens per second per T4. 23 of 130 new stories usable |
| `teacher-3`: Qwen3-14B-AWQ, vLLM 0.32.0 | 118 tokens per second per T4. 103 of 130 new stories usable. **Chosen** |
| `teacher-4`: Qwen3-14B-AWQ, new prompt | 220 tasks in 292 seconds on two T4s, without setup. 89 of 110 new stories usable |

- **Reading 1:** the primary agent read 100 random pairs from `teacher-3`. About 92 were fully true, so the gate of 95 failed. Most false lines were plot rules that the story did not support. The helper's own check rated them almost certainly true.
- **Fix:** the helper must first copy a sentence of the story as proof. Code drops the rule when that sentence is not in the story.
- **Reading 2:** 100 random pairs from `teacher-4`. 4 were untrue and 1 was borderline, so 95 or 96 were true and the gate passed narrowly.
- **After reading 2:** 11 of 89 new stories had a line that called another main character, such as a beetle, a boy or girl. Code now drops these lines, because it knows which character it picked.
- One agent read both samples, so the counts depend on one judgement. The gate is about true requests. Some helper stories still contain weak logic.

The check for sensible stories passed almost everything, so it was removed.

### Guidance, 21 December 2026

Automatic checks only, on the 60 tuning requests with the finished model. They cover length, words and paragraphs, so they are not a pass rate.

| Strength | Without a neutral request | With "Write a story." |
|---|---:|---:|
| None | 35 | |
| 1.25 | 37 | 41 |
| 1.5 | **42** | 42 |
| 2 | 40 | 36 |

The current model uses 1.5 without a neutral request. GPU tests 2 passed 13 of 13, including a kill and resume with `--init`.

### Blind review 2, 21 December 2026

This review looks for the cause of the first result. Guidance runs the model twice per token, with and without the request, and extrapolates: `none + g * (request - none)`. It works because a fifth of the training stories had no request. A strength of 2 was fixed before the review. On 36 validation requests with 4 samples each, it raised the rate of included words from 47% to 76%, and stories within 100 to 200 words fell from 143 to 126 of 144.

Two new reviewers scored 132 shuffled single attempts at temperature 0.7. A pass here needs full scores from both. Automatic checks are listed apart.

| Stories | Both reviewers pass | Full adherence, C / D | Full resolution, C / D |
|---|---:|---:|---:|
| Real validation stories | 12 of 12 | 12 / 12 | 12 / 12 |
| Familiar plot requests, no guidance | 7 of 30 | 9 / 8 | 19 / 21 |
| Familiar plot requests, guidance 2 | **17 of 30** | 21 / 21 | 18 / 18 |
| Development requests, guidance 2 | 1 of 60 | 9 / 9 | 5 / 4 |

- **Main failure: unfamiliar requests.** With guidance, the model answers 17 of 30 plot requests worded like its training data, and 1 of 60 development requests. Training requests describe events that happen in the story. The development requests give an open premise or rule and leave the events to the model.
- **Guidance helps only on familiar requests.** On the same 30, it turned 12 failures into passes and 2 passes into failures. On development requests, full resolution was 13 / 11 without guidance in review 1 and 5 / 4 with it, from different reviewers.
- With automatic checks added, the development result stays 1 of 60.
- The reviewers agreed on the pass decision for 129 of 132 items. The limits of review 1 also apply here.

The scripts and frozen scores are private in `artifacts/storygpt-v2/`.

**Next step, approved on 21 December 2026:** train on more kinds of requests, with a new unseen test. The research and the plan are in [request-following.md](research/request-following.md).

### Long run, 21 December 2026

Job [`storygpt-v2-long`](https://www.kaggle.com/code/sumit1703/storygpt-v2-long), two T4s, 7.95 hours, peak rate 2e-3. It completed all 47,300 steps. All 11 downloaded files match the receipt.

| Item | Value |
|---|---:|
| Target tokens | 2,835,090,608, all five passes |
| Median speed | 100,442 target tokens per second |
| Updates skipped by fp16 overflow | 17 |
| Final and best mean validation loss | 1.3068 |
| TinyStories / SimpleStories validation loss | 1.0534 / 1.5602 |

| Step | Mean validation loss |
|---:|---:|
| 1,000 | 2.0031 |
| 8,000 | 1.5421 |
| 20,000 | 1.4568 |
| 32,000 | 1.3751 |
| 40,000 | 1.3218 |
| 47,300 | 1.3068 |

Validation loss was still falling slightly at the end, so there is no sign of overfitting. `model-best.pt` and `model-last.pt` are the same file, SHA-256 `aa1cb8ba426461603e05bf6ad3275bb0e6444f408f1060376217e90812fb5e54`.

### Learning rate, 20 and 21 December 2026

Jobs [`storygpt-v2-rates`](https://www.kaggle.com/code/sumit1703/storygpt-v2-rates) and [`storygpt-v2-rates-2`](https://www.kaggle.com/code/sumit1703/storygpt-v2-rates-2). One run per rate, one T4 each, 2,000 steps with the full cosine schedule, 120 million target tokens. Only the peak rate differs.

| Peak rate | Mean validation loss | TinyStories | SimpleStories |
|---:|---:|---:|---:|
| 1e-3 | 1.6700 | 1.3263 | 2.0137 |
| 2e-3 | 1.6361 | 1.2979 | 1.9742 |
| 3e-3 | 1.6279 | 1.2898 | 1.9659 |
| 4e-3 | 1.6275 | 1.2917 | 1.9633 |

Two equal runs differed by about 0.002. The long run uses **2e-3**. Higher rates gain only 0.008 here, and longer schedules usually favour a lower peak. That last point is general experience, not something these short runs measured.

### Data build 1, 20 December 2026

Job [`storygpt-v2-data`](https://www.kaggle.com/code/sumit1703/storygpt-v2-data), CPU, 3.3 hours. All 11 downloaded files match the receipt.

| Item | Value |
|---|---:|
| TinyStories V2 stories kept | 2,278,498 of 2,717,493 |
| SimpleStories kept | 370,000 |
| Documents in each of 5 passes | 2,648,498 |
| Training target tokens, all passes | 2,836,582,576 |
| Training rows, all passes | 6,057,890 |
| Padding | 8.5% |
| Validation stories | 2,000 per source |

Most rejected stories were outside 100–200 words. Requests split as 20.0% none, 34.6% plot, 20.3% character, 9.8% words and 15.3% combined. Half state a length.

- **Leaks:** a separate check compared 12-token runs of the validation stories with the whole first training file. Planted copies score 1.0. The highest validation story scores 0.60 and the median is 0.14 for TinyStories and 0.01 for SimpleStories.
- **Reading:** the primary agent read 100 random pairs, 45 of them in full. No request was plainly false. One was weak: it called a secondary character the star.
