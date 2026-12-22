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

## Resume point, 22 December 2026, night

Branch `v2-story-gpt` is long-lived. PR #3 into `main` was merged on 22 December with Sumit's approval. Each later merge needs his approval again. The demo still runs version 1.

Read first: [Can the project still succeed?](research/next-steps.md). The [version 2 record](version-2.md) has the evidence in "2507 models and blind review 7" and "Qwen3-32B as helper and judge".

### Where things stand

- **The only model that clears the first milestone is the untouched Qwen3-14B-AWQ.** It passed 38 of 60 in review 7 and 37 of 60 in review 6, strict, on a single try.
- **Every free helper fails as a data source.** Qwen3-14B, Qwen3-32B and the 2507 models are read as fully true 20 to 38% of the time, and no judge beats the base rate.
- **The 2507 models are no better.** In review 7, 4B-2507 passed 19 of 60 and 30B-A3B-2507 passed 26.
- **All three stop conditions in the decision page now hold.** The student-training plan is stopped. No job is queued.
- About 7 GPU hours were left on 22 December. They reset on 26 December.

### What to do next

Sumit decides which option on the decision page to take:
- Serve the 14B with code checks and best of 4 on a Hugging Face ZeroGPU Space. This changes the public demo.
- A Gemma-4-31B smoke test on the Kaggle TPU. This is the TPU branch.
- A small LoRA on the hand-read true pairs.
- Stop and write up the study.

Each option except the last two needs his approval first.

### Rules that are easy to miss

- For a fine-tuned model use `model-last.pt`. `model-best.pt` is chosen on the old validation data, so it can still be the starting model.
- Do not read `artifacts/storygpt-v2/fresh-1/final.json` before the final test. Only code may compare training data with it.
- `artifacts/storygpt-v2/fresh-1/tuning.json` is for choosing settings, never for training.
- The automatic checks cover length, words and paragraphs only. 42 of 60 automatic passes is not a pass rate.
- The GPU test suite is longer now. `cloud/planted.py` allows 1,200 seconds per bug and counts a timeout as caught, so check that limit before using it again.
- Engine installs on Kaggle take 61 s to over 1,200 s. `cloud/ladder.py` and `cloud/teacher.py` allow 2,400 s, so give a job enough wall time for a slow install.
- When copying a job folder, update its `private` paths. Two jobs once read the wrong requests this way.
- Give every job a new folder. `cloud/render.py` refuses one that already holds results.

## Where private evidence lives

| Path | Contents |
|---|---|
| `artifacts/storygpt-v2/` | Version 2 ledger, job folders and recovered outputs |
| `artifacts/nanogpt-story-v1/prompts-dev.json` | 60 development requests, for the blind review only |
| `artifacts/nanogpt-story-v1/prompts-final.json` | 120 sealed requests. Do not open |
| `artifacts/nanogpt-story-v1/instruction-embargo.json` | Topic and constraint pairs that must stay out of training data |
| `artifacts/nanogpt-story-v1/ledger.json` | Version 1 runs and hashes |
