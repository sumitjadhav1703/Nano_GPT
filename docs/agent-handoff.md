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

## Resume point, 23 December 2026, morning

Branch `v2-story-gpt` is long-lived. `main` was at `ba1b3f5` and holds work from another session: a new demo front end, a public README, `LICENSE`, `assets/` and a cleanup. **Merge `main` into `v2-story-gpt` first**; a test merge showed no conflicts. Merges into `main` need Sumit's approval each time.

Read first: "Making our own model better" in [Can the project still succeed?](research/next-steps.md). Sumit's goal is our own model trained from scratch, not a ready-made one.

### Where things stand

- **Lever 1, varied data, is done and failed.** In review 8 the 33M model fine-tuned on 9,075 varied open pairs passed 2 of 60 in both arms, against 4 for the old fine-tune. See "Varied open data and blind review 8" in the [version 2 record](version-2.md).
- **Lever 2, a model of about 90M trained from scratch, is the last idea inside our own model.** It needs Sumit's yes. It would use about 13 GPU hours after the quota resets on 26 December.
- `main` was merged into `v2-story-gpt` on 23 December. No Kaggle job is running.

### What to do next

1. If Sumit approves the 90M run:
   - Add a `Config` of width 768 and 12 layers. Write the tests first.
   - Mix the open request pairs into the pretraining rows at a few percent.
   - Rehearse on Kaggle: cloud tests, speed and a kill-and-resume drill.
   - Then train about 1.8B tokens across two sessions.
   - Review with `review8.py`-style scripts against the 33M.
2. If he does not, write up the study and stop.
3. Ask Sumit before a merge to `main`, any demo change, the 120 sealed requests, publishing a model, the TPU branch or an MoE pilot.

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
