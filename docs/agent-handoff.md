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

## Resume point, 22 December 2026, after the second plan's step 3

**The second plan stopped at its gate.** Do not spend GPU quota until Sumit chooses the next step. The public demo, `main` and the 120 sealed requests are unchanged. The 120 fresh requests are still unread.

| Model, on the 60 tuning requests | Passed |
|---|---:|
| Own 33M model, story only (first plan) | 3 |
| Own 33M model, with copying swaps | 3 |
| SmolLM2-135M, fine-tuned (not from scratch) | 1 |
| SmolLM2-360M, fine-tuned (not from scratch) | 1 |
| SmolLM2-360M, untouched | 1 |
| Real stories | 11 of 12 |

The evidence is in the [run record](version-2.md#ready-made-models-and-copying-test-22-december-2026). In short:

- The copying swaps worked as a skill: the model finished invented words with a probability of 0.76, up from 0.14. But the stories did not get better.
- Fine-tuning taught both SmolLM2 models the length and the requested words, not plots or details.
- Models of 360M parameters or fewer do not follow these requests. The 14B helper does.

### Proposed next step, waiting for Sumit

Try a larger ready-made model, Qwen3-1.7B (Apache 2.0), before the quota resets on 26 December:

1. Write 60 stories with the untouched model on the Mac. This needs no GPU, but it needs approval to download about 3.4 GB.
2. If it does better than the 360M, fine-tune it with LoRA on a Kaggle T4 for about 2 GPU hours. Then run the same blind review.

The new code is `storygpt/ready.py`, `storygpt/copying.py` and `cloud/finetune_ready.py`. The private story files are in `artifacts/storygpt-v2/review-5-stories/`.

### Rules that are easy to miss

- For a fine-tuned model use `model-last.pt`. `model-best.pt` is chosen on the old validation data, so it can still be the starting model.
- Do not read `artifacts/storygpt-v2/fresh-1/final.json` before the final test. Only code may compare training data with it.
- `artifacts/storygpt-v2/fresh-1/tuning.json` is for choosing settings, never for training.
- The automatic checks cover length, words and paragraphs only. 42 of 60 automatic passes is not a pass rate.
- The GPU test suite is longer now. `cloud/planted.py` allows 1,200 seconds per bug and counts a timeout as caught, so check that limit before using it again.
- About 11.4 GPU hours and 20 TPU hours were left on 22 December. Both quotas reset on 26 December, and unused hours are lost.
- Give every job a new folder. `cloud/render.py` refuses one that already holds results.

## Where private evidence lives

| Path | Contents |
|---|---|
| `artifacts/storygpt-v2/` | Version 2 ledger, job folders and recovered outputs |
| `artifacts/nanogpt-story-v1/prompts-dev.json` | 60 development requests, for the blind review only |
| `artifacts/nanogpt-story-v1/prompts-final.json` | 120 sealed requests. Do not open |
| `artifacts/nanogpt-story-v1/instruction-embargo.json` | Topic and constraint pairs that must stay out of training data |
| `artifacts/nanogpt-story-v1/ledger.json` | Version 1 runs and hashes |
