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

## Resume point, 22 December 2026, after step 5

**The small training test failed its gate, so the approved plan stopped there.** Do not run the main fine-tune and do not spend GPU quota until Sumit chooses the next step. The public demo, `main` and the 120 sealed requests are unchanged. The 120 fresh requests are still unread.

| Model | Passed of 60 tuning requests |
|---|---:|
| Current | 2 |
| Story only | 3 |
| Plan, then story | 2 |

The evidence is in the [run record](version-2.md#small-training-test-22-december-2026). In short:

- The helper's stories are good: 36 of 40 pass.
- The model hardly copies unfamiliar words from the request.
- A ready-made plan does not clearly help, so writing is the weak part.

### Proposed next step, waiting for Sumit

A copying test of about 1 GPU hour. Code replaces names and nouns with rare or invented words, the same way in the request and its story, so the model must read the request. Measure copying with `artifacts/storygpt-v2/copying.py`, then repeat the blind review on the tuning requests. If copying improves but stories stay weak, the next proposal is a deeper model trained on such data after 26 December. That is a second long run and needs its own approval.

Nothing is running that matters. The queued job `storygpt-v2-teacher-tpu` is no longer needed. Leave it alone.

### Rules that are easy to miss

- For a fine-tuned model use `model-last.pt`. `model-best.pt` is chosen on the old validation data, so it can still be the starting model.
- Do not read `artifacts/storygpt-v2/fresh-1/final.json` before the final test. Only code may compare training data with it.
- `artifacts/storygpt-v2/fresh-1/tuning.json` is for choosing settings, never for training.
- The automatic checks cover length, words and paragraphs only. 42 of 60 automatic passes is not a pass rate.
- The GPU test suite is longer now. `cloud/planted.py` allows 1,200 seconds per bug and counts a timeout as caught, so check that limit before using it again.
- 12.5 GPU hours and 20 TPU hours were left after the small test. Both quotas reset on 26 December.
- Give every job a new folder. `cloud/render.py` refuses one that already holds results.

## Where private evidence lives

| Path | Contents |
|---|---|
| `artifacts/storygpt-v2/` | Version 2 ledger, job folders and recovered outputs |
| `artifacts/nanogpt-story-v1/prompts-dev.json` | 60 development requests, for the blind review only |
| `artifacts/nanogpt-story-v1/prompts-final.json` | 120 sealed requests. Do not open |
| `artifacts/nanogpt-story-v1/instruction-embargo.json` | Topic and constraint pairs that must stay out of training data |
| `artifacts/nanogpt-story-v1/ledger.json` | Version 1 runs and hashes |
