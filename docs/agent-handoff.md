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

## Resume point, 22 December 2026, evening

Branch `v2-story-gpt` is long-lived; PR #2 into `main` is merged, and each later merge needs Sumit's approval. The demo still runs version 1.

Read first:
- [version 2 record](version-2.md): "Open helper trials 2 and 3, thinking, and reading" and "Size ladder and blind review 6".
- [Thinking and more pretraining](research/thinking-and-pretraining.md): the research on plans, thinking, pretraining and Mixture of Experts, with the branches and their switch rules.

### Where things stand

- **Size ladder, untouched Qwen3, strict pass on 60 tuning requests:** 0.6B 0, 1.7B 8, 4B 24, 14B 37; real stories 9 of 12. The student will be 4B or 1.7B; both get the same LoRA fine-tune.
- **Helper data is not good enough:** only 12 to 31% of kept pairs were read as fully true; the gate is 95 of 100. Thinking did not help. The big data job has not started.
- About 9.9 GPU hours were left on 22 December. They reset on 26 December, and unused hours are lost.

### Jobs on Kaggle when this was written

Kaggle runs at most 2 GPU jobs at once. Do not start these again unless they failed.

| Job | Folder | State | What it does |
|---|---|---|---|
| `storygpt-v2-ladder-think` | `ladder-think-1` | Queued | Qwen3-1.7B and 4B with thinking on, 2 stories for each of the 60 tuning requests |
| `storygpt-v2-judge-test` | `judge-test-1` | Queued | Qwen3-14B with thinking judges the 200 pairs the reader already scored, with a checklist; the reader's verdicts are in `judge-test-1/reader.json` |
| `storygpt-v2-open-simple` | `open-simple-1` | **Not pushed yet** (rendered, waiting for a free slot) | 600 simple open tasks |

### What to do next

1. **Fetch and check** each finished job with `artifacts/storygpt-v2/fetch.sh SLUG FOLDER`. Update `ledger.json`.
2. **Push `open-simple-1`** once a slot is free: `kaggle kernels push -p artifacts/storygpt-v2/open-simple-1`. Check first that the slug does not exist yet.
3. **Judge test:**
   - Read the last `VERDICT: PASS` or `VERDICT: FAIL` line of each answer, and compare it with `reader.json`.
   - The judge is useful only if most of what it passes is true. Aim for at least 90% precision with a fair share kept, for example at least 40 of the 58 true pairs.
   - If it works, add it to the data job as the last filter. It can also grade stories for DPO later.
4. **Simple trial:** measure the keep rate, then have one independent agent read 100 kept pairs, judged the same way as before (the prompt is in the record).
5. **Decide the data:**
   - If simple specs plus the judge reach about 90 or more true of 100, start the big data job with the rest of the week's hours.
   - If not, do not spend the hours. Report to Sumit, and consider using the human-written tuning style with the judge, or a stronger helper (Qwen3-32B-AWQ across both T4s).
6. **Thinking side test:**
   - Run the code checks on the stories (`thought_words` gives the thinking length).
   - Build a blind review like `artifacts/storygpt-v2/review6.py` only if the code checks look clearly better than with thinking off.
7. **After 26 December:** LoRA SFT of Qwen3-4B and 1.7B on request, plan and story; the 33M plan comparison (branch B); review with the 20% dev gate.
8. **Ask Sumit before:** another merge to `main`, any demo change, the 120 sealed requests, publishing a model, a from-scratch long run of a bigger own model (branch C, the TPU), or an MoE pilot.

### Rules that are easy to miss

- For a fine-tuned model use `model-last.pt`. `model-best.pt` is chosen on the old validation data, so it can still be the starting model.
- Do not read `artifacts/storygpt-v2/fresh-1/final.json` before the final test. Only code may compare training data with it.
- `artifacts/storygpt-v2/fresh-1/tuning.json` is for choosing settings, never for training.
- The automatic checks cover length, words and paragraphs only. 42 of 60 automatic passes is not a pass rate.
- The GPU test suite is longer now. `cloud/planted.py` allows 1,200 seconds per bug and counts a timeout as caught, so check that limit before using it again.
- About 11 GPU hours and 20 TPU hours were left late on 22 December. Both quotas reset on 26 December, and unused hours are lost.
- Give every job a new folder. `cloud/render.py` refuses one that already holds results.

## Where private evidence lives

| Path | Contents |
|---|---|
| `artifacts/storygpt-v2/` | Version 2 ledger, job folders and recovered outputs |
| `artifacts/nanogpt-story-v1/prompts-dev.json` | 60 development requests, for the blind review only |
| `artifacts/nanogpt-story-v1/prompts-final.json` | 120 sealed requests. Do not open |
| `artifacts/nanogpt-story-v1/instruction-embargo.json` | Topic and constraint pairs that must stay out of training data |
| `artifacts/nanogpt-story-v1/ledger.json` | Version 1 runs and hashes |
