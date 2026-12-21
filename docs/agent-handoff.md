# NanoGPT agent handoff

Copy this block into the next agent. Give it the same workspace, including the private files under `artifacts/`. A fresh Git checkout does not have them.

```text
Continue NanoGPT version 2 in /Users/sumitjadhav/Nano_GPT on v2-story-gpt.
Read AGENTS.md and docs/version-2.md. The task list, interfaces and run record
in docs/version-2.md are the current state. docs/version-1.md explains what
already failed. Check git status and the Kaggle job list before starting
anything, and preserve existing work.

Train only on free cloud CUDA GPUs. Keep the five lecture files byte for byte.
Keep the sealed requests closed. Ask Sumit before merging to main, changing the
public demo, opening the sealed requests or starting a second long run.
```

## Resume point, 21 December 2026, evening, during step 4

Sumit approved the plan in [request-following.md](request-following.md) on 21 December 2026. It covers private Kaggle jobs and one fine-tune of up to 4 hours. Do not repeat the long run. The public demo, `main` and the 120 sealed requests are unchanged.

| Step | State |
|---|---|
| 1. Save the research | Done |
| 2. Freeze 120 fresh and 60 tuning requests | Done. Both hashes are in the ledger under `fresh-1` |
| 3. Guidance, plan step, trainer `--init` | Done. All 13 GPU tests pass. Guidance 1.5 without a neutral request is chosen for the current model |
| 4. Training data | First pilot failed. Two new trials are on Kaggle. The builder, its Kaggle job and the leak check are written |
| 5 to 8. Small test, main fine-tune, blind test, decision | Not started |

### Two Kaggle jobs were queued or running at this point

Check their state first. Do not push either again unless it failed. Do not cancel a queued TPU job, because it would lose its place.

| Job | Local folder | Helper model |
|---|---|---|
| `sumit1703/storygpt-v2-teacher-tpu`, version 1 | `artifacts/storygpt-v2/teacher-2` | Qwen3-32B on a TPU, 300 read and 300 write tasks |
| `sumit1703/storygpt-v2-teacher`, version 2 | `artifacts/storygpt-v2/teacher-3` | Qwen3-8B-AWQ and Qwen3-14B-AWQ on one T4 each, the same 130 read and 130 write tasks |

Both also judge the 209 reviewed stories.

### What the first pilot showed

Folder `teacher-1`. Each model finished 512 of 1,209 tasks before the job killed it at the time limit.

- **Speed:** about 24 written tokens per second with vLLM 0.10.2. A public benchmark of Qwen3-4B on the same GPU with vLLM 0.32.0 reports 24 for one request at a time and 206 for 64 together. The likely cause is that our requests ran one by one. The new GPU trial tests this.
- **New stories:** 1 of 125 usable per model. Almost all had fewer than 100 words.
- **Requests:** many retold the whole plot. The helper now writes an idea, a start, a rule and an ending, and code joins them.
- **Judging:** Qwen3-8B-AWQ ranked a story that both reviewers passed above another story 88% of the time, and Qwen3-4B 84%.

### What to do next

1. Download each finished job into an `output` folder beside its `job.json`, and check every file against `receipt.json`.
2. Read the log lines `MIXED_UP`, `PROGRESS` and `STOPPED_ON_TIME`. `MIXED_UP` counts wrong answers when 32 tasks run together, a known TPU bug.
3. Compare the helpers on speed, usable stories, request quality, and their judgements of the 209 stories against the reviewers' scores in `teacher-1/reviewed.json`. If the GPU trial is good enough, do not wait for the TPU.
4. Choose the helper and the `--fit` and `--logic` limits. Read 100 random accepted pairs. At least 95 must be fully true, or fix the prompts in `storygpt/teach.py` and repeat.
5. Make the first third of the data with `cloud/teacher.py` (`"split": true` on two GPUs, new task ranges). Scale it to the measured speed.
6. Run `artifacts/storygpt-v2/request_leaks.py OUT.json ANSWERS.jsonl`. It prints counts only and writes the ids for `drop.json`. Then build both forms with `cloud/finetune.py`.
7. Run the small training test, one T4 per form, peak learning rate 2e-4. Review it blind on the 60 tuning requests beside the current model. Continue only if at least 9 of 60 pass and it is clearly better. Otherwise stop and tell Sumit.

### Rules that are easy to miss

- Do not read `artifacts/storygpt-v2/fresh-1/final.json` before the final test. Only code may compare training data with it.
- `artifacts/storygpt-v2/fresh-1/tuning.json` is for choosing settings, never for training.
- The automatic checks cover length, words and paragraphs only. 42 of 60 automatic passes is not a pass rate.
- The GPU test suite is longer now. `cloud/planted.py` allows 1,200 seconds per bug and counts a timeout as caught, so check that limit before using it again.
- 16.5 GPU hours and 20 TPU hours were left before these two jobs. Both quotas reset on 26 December.

## Where private evidence lives

| Path | Contents |
|---|---|
| `artifacts/storygpt-v2/` | Version 2 ledger, job folders and recovered outputs |
| `artifacts/nanogpt-story-v1/prompts-dev.json` | 60 development requests, for the blind review only |
| `artifacts/nanogpt-story-v1/prompts-final.json` | 120 sealed requests. Do not open |
| `artifacts/nanogpt-story-v1/instruction-embargo.json` | Topic and constraint pairs that must stay out of training data |
| `artifacts/nanogpt-story-v1/ledger.json` | Version 1 runs and hashes |
