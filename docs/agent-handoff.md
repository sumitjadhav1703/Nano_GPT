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

## Resume point, 21 December 2026, night, during step 4

Sumit approved the plan in [request-following.md](request-following.md) on 21 December 2026. It covers private Kaggle jobs and one fine-tune of up to 4 hours. Do not repeat the long run. The public demo, `main` and the 120 sealed requests are unchanged.

| Step | State |
|---|---|
| 1 to 3. Research, frozen requests, guidance, plan step, `--init` | Done |
| 4. Training data | The helper is chosen and the reading gate passed. The first third is on Kaggle |
| 5 to 8. Small test, main fine-tune, blind test, decision | Not started |

### Kaggle jobs at this point

Check their state first. Do not push either again unless it failed. Do not cancel a queued job.

| Job | Local folder | Work |
|---|---|---|
| `sumit1703/storygpt-v2-teacher`, version 4 | `artifacts/storygpt-v2/teacher-5` | First third of the data: 4,000 read and 4,000 write tasks, both T4s, about 3 hours. Its receipt says purpose `data-1` |
| `sumit1703/storygpt-v2-teacher-tpu`, version 1 | `artifacts/storygpt-v2/teacher-2` | Qwen3-32B trial with the old prompt. No longer needed for a decision |

### What to do next

1. Run `artifacts/storygpt-v2/fetch.sh storygpt-v2-teacher teacher-5`. It downloads the job and checks every hash.
2. Run `artifacts/storygpt-v2/request_leaks.py OUT.json ANSWERS.jsonl...`. It prints counts only and writes the ids for `drop.json`.
3. Build both forms with `cloud/finetune.py`: `fit` 0.98, 8 passes, 7,000 demands per pass, half old data.
4. Run the small training test with `cloud/train.py`, one T4 per form, starting from the finished model, peak learning rate 2e-4.
5. Review it blind on the 60 tuning requests beside the current model. Continue only if at least 9 of 60 pass and it is clearly better. Otherwise stop and tell Sumit.

### Rules that are easy to miss

- Do not read `artifacts/storygpt-v2/fresh-1/final.json` before the final test. Only code may compare training data with it.
- `artifacts/storygpt-v2/fresh-1/tuning.json` is for choosing settings, never for training.
- The automatic checks cover length, words and paragraphs only. 42 of 60 automatic passes is not a pass rate.
- The GPU test suite is longer now. `cloud/planted.py` allows 1,200 seconds per bug and counts a timeout as caught, so check that limit before using it again.
- 15.8 GPU hours and 20 TPU hours were left before `teacher-5`. Both quotas reset on 26 December.
- Give every job a new folder. `cloud/render.py` refuses one that already holds results.

## Where private evidence lives

| Path | Contents |
|---|---|
| `artifacts/storygpt-v2/` | Version 2 ledger, job folders and recovered outputs |
| `artifacts/nanogpt-story-v1/prompts-dev.json` | 60 development requests, for the blind review only |
| `artifacts/nanogpt-story-v1/prompts-final.json` | 120 sealed requests. Do not open |
| `artifacts/nanogpt-story-v1/instruction-embargo.json` | Topic and constraint pairs that must stay out of training data |
| `artifacts/nanogpt-story-v1/ledger.json` | Version 1 runs and hashes |
