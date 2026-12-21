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

## Resume point, 22 December 2026, during step 5

Sumit approved the plan in [request-following.md](request-following.md) on 21 December 2026. It covers private Kaggle jobs and one fine-tune of up to 4 hours. Do not repeat the long run. The public demo, `main` and the 120 sealed requests are unchanged.

| Step | State |
|---|---|
| 1 to 3. Research, frozen requests, guidance, plan step, `--init` | Done |
| 4. Training data | First third done: 6,974 helper stories, verified. The rest waits for the result of step 5 |
| 5. Small training test | On Kaggle: `sumit1703/storygpt-v2-small-test`, version 1, folder `artifacts/storygpt-v2/small-test-1` |
| 6 to 8. Main fine-tune, blind test, decision | Not started |

Do not push the small test again unless it failed. The queued job `storygpt-v2-teacher-tpu` is no longer needed. Leave it alone.

### What to do next

1. Run `artifacts/storygpt-v2/fetch.sh storygpt-v2-small-test small-test-1`.
2. Run `artifacts/storygpt-v2/review3.py tune` and pick the guidance strength of each arm by its automatic passes.
3. Run `review3.py make G_STORY G_PLAN`. Give `review-3/blind.csv` to two new reviewers in separate folders. Freeze both score files with SHA-256, then run `review3.py score`.
4. Continue only if at least 9 of 60 pass and it is clearly better than the current model. Otherwise stop, find out why and tell Sumit.

Use `model-last.pt` for the fine-tuned arms. `model-best.pt` is chosen on the old validation data, so it can still be the starting model.

### Rules that are easy to miss

- Do not read `artifacts/storygpt-v2/fresh-1/final.json` before the final test. Only code may compare training data with it.
- `artifacts/storygpt-v2/fresh-1/tuning.json` is for choosing settings, never for training.
- The automatic checks cover length, words and paragraphs only. 42 of 60 automatic passes is not a pass rate.
- The GPU test suite is longer now. `cloud/planted.py` allows 1,200 seconds per bug and counts a timeout as caught, so check that limit before using it again.
- 12.8 GPU hours and 20 TPU hours were left before the small test. Both quotas reset on 26 December.
- Give every job a new folder. `cloud/render.py` refuses one that already holds results.

## Where private evidence lives

| Path | Contents |
|---|---|
| `artifacts/storygpt-v2/` | Version 2 ledger, job folders and recovered outputs |
| `artifacts/nanogpt-story-v1/prompts-dev.json` | 60 development requests, for the blind review only |
| `artifacts/nanogpt-story-v1/prompts-final.json` | 120 sealed requests. Do not open |
| `artifacts/nanogpt-story-v1/instruction-embargo.json` | Topic and constraint pairs that must stay out of training data |
| `artifacts/nanogpt-story-v1/ledger.json` | Version 1 runs and hashes |
