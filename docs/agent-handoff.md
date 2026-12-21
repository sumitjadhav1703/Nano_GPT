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

## Resume point, 21 December 2026, during step 4

Sumit approved the plan in [request-following.md](request-following.md) on 21 December 2026. It covers private Kaggle jobs and one fine-tune of up to 4 hours. Do not repeat the long run. The public demo, `main` and the 120 sealed requests are unchanged.

| Step | State |
|---|---|
| 1. Save the research | Done |
| 2. Freeze 120 fresh and 60 tuning requests | Done. Both hashes are in the ledger under `fresh-1` |
| 3. Guidance, plan step, trainer `--init` | Code done, 242 local tests pass. Guidance 1.5 without a neutral request is chosen for the current model |
| 4. Training data | Helper pilot on Kaggle. The builder and its Kaggle job are written |
| 5 to 8. Small test, main fine-tune, blind test, decision | Not started |

### Two Kaggle jobs were running at this point

Check their state first. Do not push either again while it runs.

| Job | Local folder | Purpose |
|---|---|---|
| `sumit1703/storygpt-v2-teacher` | `artifacts/storygpt-v2/teacher-1` | Two Qwen3 models on the same 600 read and 400 write tasks, plus 209 reviewed stories to judge |
| `sumit1703/storygpt-v2-gpu-tests` | `artifacts/storygpt-v2/gpu-tests-2` | The GPU test suite, with the new `--init` tests |

### What to do next

1. Download both outputs into an `output` folder beside each `job.json`, and check every file against `receipt.json`.
2. GPU tests: all must pass before any run with `--init`. Fix a failure first.
3. Pilot: this is the first run of the helper software on Kaggle, so read the log if it failed. Compare both models on speed, failed answers, and the yes share for the 209 reviewed stories against the reviewers' scores. The reviewers' scores are in `teacher-1/reviewed.json`.
4. Choose the helper and the `--fit` and `--logic` limits. Read 100 random accepted pairs. At least 95 must be fully true, or fix the prompts in `storygpt/teach.py` and repeat.
5. Write the leak check. Code compares helper requests with the development, fresh and tuning requests and prints only counts and answer ids. The ids go into `drop.json` for `cloud/finetune.py`.
6. Make the first third of the data with `cloud/teacher.py` (`"split": true`, new task ranges), then build both forms with `cloud/finetune.py`.
7. Run the small training test, one T4 per form, peak learning rate 2e-4. Review it blind on the 60 tuning requests beside the current model. Continue only if at least 9 of 60 pass and it is clearly better. Otherwise stop and tell Sumit.

### Rules that are easy to miss

- Do not read `artifacts/storygpt-v2/fresh-1/final.json` before the final test. Only code may compare training data with it.
- `artifacts/storygpt-v2/fresh-1/tuning.json` is for choosing settings, never for training.
- The automatic checks cover length, words and paragraphs only. 42 of 60 automatic passes is not a pass rate.
- The GPU test suite is longer now. `cloud/planted.py` allows 1,200 seconds per bug and counts a timeout as caught, so check that limit before using it again.
- About 17.5 GPU hours were left before these two jobs finished. The quota resets on 26 December.

## Where private evidence lives

| Path | Contents |
|---|---|
| `artifacts/storygpt-v2/` | Version 2 ledger, job folders and recovered outputs |
| `artifacts/nanogpt-story-v1/prompts-dev.json` | 60 development requests, for the blind review only |
| `artifacts/nanogpt-story-v1/prompts-final.json` | 120 sealed requests. Do not open |
| `artifacts/nanogpt-story-v1/instruction-embargo.json` | Topic and constraint pairs that must stay out of training data |
| `artifacts/nanogpt-story-v1/ledger.json` | Version 1 runs and hashes |
