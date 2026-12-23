# Can the project still succeed?

Sumit asked on 22 December 2026 whether to stop the project if the model cannot be made better, or whether there is still a way. This page gives the answer, the evidence and the order of the next tests. The full notes behind it are in [free teachers and judges](notes/free-teachers-and-judges.md).

## Short answer

**Training our own small model to follow open requests has reached the limit of free hardware. Stop that line. A working result already exists without training: the untouched Qwen3-14B passes 38 of 60 strict requests, above the first milestone of 30.**

1. **Stop investing in the own 33M model for open requests.**
   - It writes fluent stories but passes 1 to 3 of 60 new requests, and the research says its size is the limit.
   - It stays as the documented from-scratch line.
2. **Stop trying to make student data with any helper we can run for free.**
   - Qwen3-14B, Qwen3-32B and the two 2507 models all write stories that a strict reader finds fully true only 20 to 38% of the time.
   - None can judge plot logic better than chance. The best measured precision was 0.35, against a base rate of 0.32.
   - Training a student on that data would copy its faults. Reading every pair by hand does not scale to the thousands of stories a student needs.
3. **Newer model releases did not help.**
   - Qwen3-4B-Instruct-2507 passed 19 of 60 and Qwen3-30B-A3B-Instruct-2507 passed 26 of 60, against 38 for the 14B.
   - Their published writing scores do not carry over to strict request-following.
4. **What remains is a product, not a research result.**
   - Serve Qwen3-14B with code checks and best of 4. Code checks alone raise it from 49 to 55 of 60 on tuning.
   - Report the single-try rate beside the best-of-4 rate.
   - Hosting it needs a GPU. Hugging Face ZeroGPU is the only free option found. Changing the public demo needs Sumit's approval.

The release gate of 96 of 120 is probably out of reach as it is measured, because the strict reviewers also reject 11 to 25% of real stories. Whether to change the gate is Sumit's decision.

## The evidence

| Finding | Measured |
|---|---|
| Own 33M model, from scratch | 2 of 60; at most 3 of 60 after request fine-tunes |
| Untouched Qwen3 0.6B / 1.7B / 4B / 14B, strict blind review | 0 / 8 / 24 / 37 of 60 |
| Real stories under the same reviewers | 9 of 12 (75%). 56 of 63 (89%) across all reviews so far |
| Qwen3-14B helper data, fully true by a careful reader | 31, 24, 30 and 38% across four trials |
| Qwen3-14B as a judge with thinking and a checklist | Precision 29% against a base rate of 29% |
| Qwen3 thinking mode on 1.7B, 4B and 14B | No gain on code checks |

The research agrees with these numbers:
- **Judges mirror their own skill.** JudgeBench found that a judge's accuracy follows its own solving ability.
- **Open 32 to 70B models find plot holes at near-random rates.** On FlawedFictions they scored 0.53 to 0.57, against 0.76 for people.
- **Noisy data harms supervised training.** In RobustFT, 30% wrong labels pushed a model below its untuned score.
- **Small, clean sets beat large noisy ones.** LIMA, AlpaGasus, Superfiltering and WritingBench all found this.

So training a student on unfiltered Qwen3-14B stories would copy their faults.

## Newer models, tested

Qwen's model cards report large writing gains for the 2507 releases. These are Qwen's own figures.

| Model | Creative Writing v3 | WritingBench | Our strict review 7 |
|---|---:|---:|---:|
| Qwen3-4B, thinking off | 53.6 | 68.5 | 21 of 60 |
| Qwen3-4B-Instruct-2507 | 83.5 | 83.4 | 19 of 60 |
| Qwen3-30B-A3B-Instruct-2507 | 86.0 | 85.5 | 26 of 60 |
| Qwen3-14B-AWQ | | | 38 of 60 |

The benchmark gains do not show on our review: the 2507 models are no better on strict request-following. The research agent also named Gemma-4-31B and Qwen3.8-27B as stronger story writers and judges. They are newer than our own knowledge and not verified here. Gemma 4 does not run on a T4 without patches, so testing it would need the Kaggle TPU. That is the TPU branch, which needs Sumit's approval.

## Free resources, checked

| Resource | What it gives | Verdict |
|---|---|---|
| Kaggle, 2×T4 | About 30 hours a week; Qwen3-14B made about 2,700 tasks an hour | Main workhorse |
| Kaggle TPU v5e-8 | About 20 hours a week, 128 GB, enough for 31 to 32B models at full precision | Worth a smoke test; vLLM calls v5e "experimental" and our last TPU job was cancelled in the queue |
| Groq free plan | About 100 requests a day per model | Only for auditing samples |
| OpenRouter free models | 50 requests a day | Only for auditing samples |
| Cerebras | No free tier now | No |
| Gemini API | Terms forbid developing models that compete, and free-tier data is used | No |
| Hugging Face ZeroGPU Spaces | Free accounts can host two; visitors get a few GPU minutes a day | The only free way to serve a 4B model quickly |
| Streamlit Community Cloud | About 2.7 GB of memory | Fits Qwen3-1.7B at 4 bits (1.3 GB), not 4B (2.5 GB) |

Training another model on the outputs of Claude, the assistant that runs these agents, is not allowed under Anthropic's terms. Claude agents are used here only to review and measure, never to write training stories.

## The tests that were run

1. **The 2507 models, untouched** (`storygpt-v2-ladder-2507`, blind review 7). 4B-2507 passed 19 of 60 and 30B-A3B-2507 passed 26 of 60; the 14B passed 38 of 60 under the same reviewers. Not used.
2. **Qwen3-32B as helper and judge** (`storygpt-v2-open-32b`, `storygpt-v2-judge-32b`). As a writer it kept 216 of 300 stories against 175 for the 14B, but a blind reader found as few fully true: 14 against 10 of 50, within chance. As a judge its precision was 0.35 against a base rate of 0.32. Not used.

## Options left

| Option | Cost | Expected gain | Needs approval |
|---|---|---|---|
| Serve Qwen3-14B with code checks and best of 4 on a Hugging Face ZeroGPU Space | A few hours of work | A demo that passes about 60% on a single try | Yes: changes the public demo |
| Gemma-4-31B on the Kaggle TPU as writer and judge | 1 TPU hour for a smoke test | Unknown. It is the only free model with a published judge score well above ours | Yes: TPU branch |
| LoRA-tune Qwen3-1.7B or 4B on the few hundred hand-read true pairs | 2–4 GPU hours | Small. A few hundred pairs teach style, not plot logic | No |
| Stop and write up the study | None | A clear record of what free hardware can and cannot do | No |

## Making our own model better

Sumit made the goal clear on 22 December: the project is the model built from scratch, not a ready-made model on a page. So the question is what is still untried inside our own model. Two levers remain.

**1. Many more, and more varied, requests in its training.**
- The fine-tunes so far used 3,104 helper stories, built from 71 objects, 72 places and 45 goals.
- The new open data has a random premise, twist and voice for every request, and a plan before each story.
- The TinyStories authors trained their instruction models on requests for every story in the corpus, not on a small set at the end. Our model saw requests only in a short fine-tune.
- Test now: two data jobs (`storygpt-v2-open-big-1` and `-2`) write about 5,000 to 6,000 new pairs with this week's last GPU hours. Then the 33M model is fine-tuned on them in two arms, story only and plan then story, and measured on the dev requests and a blind review.
- Expected gain (an estimate): small. On the request style it was trained on, the 33M model passed only 7 of 40 while its helper passed 36 of 40. So data alone does not close the gap.
- **Result, 23 December (review 8):** no gain. Fine-tuned on 9,075 varied pairs, the 33M model passed 2 of 60 in both arms, against 4 of 60 for the old fine-tune. Varied data does not help at this size.

**2. A bigger model of our own, trained from scratch, with requests from the start.**
- The same code (`storygpt/model.py`) scales by changing `Config`.
- The long run reached about 98,000 tokens a second on two T4s for 33M parameters, about 19 TFLOPS in use.

| Own model | Shape | Tokens (about 20 per parameter) | Time on two T4s (estimate) |
|---|---|---:|---:|
| 33M (now) | width 512, 10 layers | 2.8B | 7.95 h (measured) |
| about 90M | width 768, 12 layers | 1.8B | about 13 h |
| about 125M | width 768, 18 layers | 2.5B | about 26 h |

- About 90M fits one week of Kaggle GPU hours, across two sessions with the tested resume.
- The new open requests would be mixed into pretraining at a few percent, so the model learns requests all along.
- Expected gain (an estimate): better copying of names and words, fewer role swaps, but not 30 of 60. The untouched Qwen3-0.6B passed 0 and 1.7B passed 8, though they are general models, not story models.
- This is a big from-scratch run, so it needs Sumit's approval.

**Ruled out for our own model:**
- More passes over the same data: the loss was flat.
- Mixture of Experts: see [thinking and pretraining](thinking-and-pretraining.md).
- Thinking: it hurts models of 3B or less.
- A much larger model on the Kaggle TPU: needs a JAX port first, because PyTorch/XLA is deprecated.

## When to stop

These were the stop conditions set before the tests:
- the best untouched 2507 student passes fewer than about 20 of 60 (**met**: 19 of 60);
- no helper writes more than about half its stories fully true (**met**: at most 38%);
- no judge beats the base rate (**met**: 0.35 against 0.32).

All three now hold. Training a small student of our own cannot reach the goal on free hardware. The working answer is the untouched 14B with code checks.
