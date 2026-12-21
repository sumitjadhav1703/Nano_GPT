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

### Next steps, approved by Sumit on 22 December 2026

[Why the story models fail](improvement-research.md) has the diagnosis, the sources and the judged list of ideas. The approved order:

1. **Document and merge `v2-story-gpt` into `main`.** Done on 22 December. No demo file changed.
2. **Fresh dev suite:** 200 open requests written by an agent that saw no data, kept private in `artifacts/storygpt-v2/fresh-2/`.
3. **Size ladder, writing only:** untouched Qwen3-0.6B, 1.7B and 4B and the Qwen3-14B-AWQ helper, on the 60 tuning and 200 dev requests, with thinking mode off. Pick the smallest student within 5 passes of the next size (default 1.7B). If the helper passes under 70% of tuning requests, fix its prompt first.
4. **Varied data:** extend `storygpt/teach.py` with random premises and about 20 kinds of plot rule, varied wording, and a plan before each story. Target 30,000 to 40,000 checked pairs.
5. **After 26 December:**
   - a LoRA fine-tune of the chosen Qwen3;
   - the same data for the 33M model, as a comparison;
   - a review, with a gate of 20% of dev requests;
   - then checklist-graded DPO and best-of-4 with code checks.
6. **Ask Sumit before:** the 120 sealed requests, any demo change, publishing a model, or a from-scratch long run of a bigger own model.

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
