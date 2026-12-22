# Can the project still succeed?

Sumit asked on 22 December 2026 whether to stop the project if the model cannot be made better, or whether there is still a way. This page gives the answer, the evidence and the order of the next tests. The full notes behind it are in [free teachers and judges](notes/free-teachers-and-judges.md).

## Short answer

**Do not stop the project, but stop two things in it.**

1. **Stop investing in the own 33M model for open requests.**
   - It writes fluent stories but passes 1 to 3 of 60 new requests, and the research says its size is the limit.
   - It stays as the documented from-scratch line.
2. **Stop trying to fix the data with Qwen3-14B alone.**
   - Its stories are fully true only 12 to 38% of the time, whatever the prompt.
   - As a judge it cannot tell true from untrue: precision 29%, the same as the base rate.

**The goal is still reachable at the milestone level.** The way there is a newer, stronger model family, the 2507 Qwen3 releases, which is being tested now. Code checks and best-of-several then fix the hard demands.

The release gate of 96 of 120 may be out of reach as it is measured today, because the strict reviewers also reject 11 to 25% of real stories. Whether to change the gate is Sumit's decision.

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

## What changed: newer and stronger models

Qwen's model cards report large writing gains for the 2507 releases. These are Qwen's own figures, not checked independently.

| Model | Creative Writing v3 | WritingBench | IFEval |
|---|---:|---:|---:|
| Qwen3-4B, thinking off (the one we tested) | 53.6 | 68.5 | 81.2 |
| Qwen3-4B-Instruct-2507 | 83.5 | 83.4 | 83.4 |
| Qwen3-30B-A3B-Instruct-2507 | 86.0 | 85.5 | 84.7 |

All are Apache 2.0.
- The 4B-2507 fits a T4 in fp16 and would be the student.
- The 30B-A3B-2507 has 30B parameters but uses only 3B for each token, so it is fast. Compressed to 4 bits, it fits across our two T4s and would be the helper.

The research agent also reported Gemma-4-31B and Qwen3.8-27B as stronger story writers and judges. These are newer than our own knowledge and are not verified here. Gemma 4 does not yet run on a T4 without patches, so it would need the Kaggle TPU.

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

## The tests, in order

Each test is cheap and changes the next step.

1. **Running now: the 2507 models, untouched** (`storygpt-v2-ladder-2507`).
   - Qwen3-4B-Instruct-2507 and Qwen3-30B-A3B-Instruct-2507 write 4 stories for each of the 60 tuning and 200 dev requests.
   - Code checks, then the same blind review as review 6.
   - If the 4B-2507 passes 30 of 60 untouched, the first milestone is met before any training.
2. **Running now: Qwen3-32B as helper and judge** (`storygpt-v2-open-32b`, `storygpt-v2-judge-32b`).
   - It writes on the same 300 simple specs as the 14B, and judges the 300 pairs that readers already labelled.
   - **Result:** as a writer it kept 216 of 300 against 175 for the 14B, but read fully true only 14 of 50 against 10 of 50, within chance. As a judge its precision was 0.35 against a base rate of 0.32. It is not the answer.
3. **If the 30B-A3B-2507 writes much truer stories than the 14B,** it becomes the helper.
   - Its stories go through code checks and best-of-4.
   - Each kept pair is read for one located fault, and the fault is rewritten.
   - A judge is used only if it beats the base rate by a clear margin on the 300 labels.
4. **LoRA fine-tune of the best student** on the cleanest few thousand pairs. Then measure on dev, and report the single-try rate beside the best-of-4 rate.
5. **Ask Sumit about the gate.** With the reviewers passing 75 to 89% of real stories, a measured 80% is close to the ceiling. One option is to keep the reviewers and calibrate the gate against the real-story pass rate.

## When to stop

Stop the request-following goal, and keep the project as a documented study, if all of these hold:
- the best untouched 2507 student passes fewer than about 20 of 60;
- no helper writes more than about half its stories fully true;
- no judge beats the base rate.

Then the free hardware cannot reach the goal, and more effort would not change that.
