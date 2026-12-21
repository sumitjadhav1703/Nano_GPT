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

## Resume point, 22 December 2026, Phase B running

`v2-story-gpt` was merged into `main` as PR #2 on 22 December. The demo still runs version 1 and was checked after the merge. Work continues on `v2-story-gpt`, a long-lived branch. Each later merge to `main` needs Sumit's approval again.

[Why the story models fail](improvement-research.md) has the diagnosis, the sources and the approved plan.

### Done

- **Fresh dev suite:** `artifacts/storygpt-v2/fresh-2/dev.json`, 200 requests, SHA-256 `ffb0af448b313766c0a5141b101d8d392f46caf6e0577095ecaaa9cb30bde420`.
  - 40 per group: topic, character-setting, plot-rule, multi-constraint and contrast.
  - Names are in `required_terms`, as in the tuning set. The app reader demands a name only after "named".
- **Writing-only job:** `cloud/ladder.py` and `cloud/ladder_worker.py`.
- **Open helper tasks** (`storygpt/teach.py`):
  - Code picks two seed words from about 400, a plot rule from `TWISTS`, a voice, and demands the app can read.
  - The helper writes the request, a plan and the story.
  - `parse_open` keeps only answers whose request reads back to the same demands and whose story passes every check.
  - A separate agent planted 50 bugs. The tests now catch every one that matters, and 3 real bugs were fixed in `d2534e8`.

### Running on Kaggle when this was written

Do not start these again unless they failed:

| Job | Folder | What it does |
|---|---|---|
| `storygpt-v2-ladder` | `ladder-1` | Untouched Qwen3-0.6B, 1.7B and 4B on GPU 0, and Qwen3-14B-AWQ on GPU 1. 4 stories for each of 260 requests (60 tuning + 200 dev), thinking off |
| `storygpt-v2-open-trial` | `open-trial-1` | 600 open helper tasks on two T4s. It ran the code from before `d2534e8`, so it keeps slightly too few answers |

About 11 GPU hours were left. They reset on 26 December, and unused hours are lost.

### What to do next

1. **Fetch and check both jobs** with `artifacts/storygpt-v2/fetch.sh SLUG FOLDER`; the receipt hashes must match. Update `ledger.json`.
2. **Ladder results:**
   - Run the code checks (`storygpt.checks.check_story`) on all 4 attempts. Report first-attempt and best-of-4 rates per model, for tuning and dev separately.
   - Mix the first attempt of each model on the 60 tuning requests with 12 real stories, as `review5.py make` does.
   - Two new blind reviewers score them. Freeze the scores, then open the key.
   - **Choose the student:** the smallest Qwen3 within 5 passes of the next size up; the default is 1.7B. If the 14B helper passes under 42 of 60 (70%), fix its prompt before generating data.
3. **Open trial results:**
   - Keep rate and its reasons. The helper's fit and logic shares.
   - Read 100 random kept pairs; at least 95 must be fully true.
   - Add `fresh-2/dev.json` to `SETS` in `artifacts/storygpt-v2/request_leaks.py` and leak-check against the tuning, dev and sealed sets (by code only).
4. **If the trial passes,** start the big open job before 26 December. Version `storygpt-v2-open-trial` or use a new slug, with `"open": [600, N]`, so that it uses the remaining hours. The target is 30,000 to 40,000 kept pairs in total, so finish after the reset.
5. **After 26 December:**
   - LoRA SFT of the chosen Qwen3 on the request, plan and story data. Extend `storygpt/ready.py` with `peft`: rank 64, all linear layers, rate 1e-4 to 2e-4, 1 to 2 passes, fp16.
   - The 33M comparison.
   - A review on tuning plus dev, with a gate of 20% of dev requests.
   - Then checklist-graded DPO and best-of-4.
6. **Ask Sumit before:** another merge to `main`, any demo change, the 120 sealed requests, publishing a model, or a from-scratch long run of a bigger own model.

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
