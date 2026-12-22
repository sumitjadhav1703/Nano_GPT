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

## Resume point, 23 December 2026

Branch `v2-story-gpt` is long-lived. `main` was at `ba1b3f5` and holds work from another session: a new demo front end, a public README, `LICENSE`, `assets/` and a cleanup. **Merge `main` into `v2-story-gpt` first**; a test merge showed no conflicts. Merges into `main` need Sumit's approval each time.

Read first: "Making our own model better" in [Can the project still succeed?](research/next-steps.md). Sumit's goal is our own model trained from scratch, not a ready-made one.

### Where things stand

- The untouched Qwen3-14B passes 38 of 60. Our 33M model passes 1 to 3. The 2507 and 32B models did not help.
- Two levers remain for our own model:
  1. Many more varied requests: running now.
  2. A model of about 90M trained from scratch: waiting for Sumit's yes.
- `storygpt/finetune.py` now reads open answers (request, plan, story). Tests are in `tests/test_v2_finetune.py`.
- `cloud/common.py` `install_engine` retries a stalled vLLM install: three tries, 900 s each.

### Jobs on Kaggle when this was written

Do not start these again unless they failed, and do not cancel a queued job.

| Job | Folder | State | What it does |
|---|---|---|---|
| `storygpt-v2-open-big-1` v2 | `open-big-1` | Pushed 23 Dec | 14B helper writes open tasks `open-3000` onwards, full specs, 2.5 h. v1 failed at the install; its log is in `output-v1-failed` |
| `storygpt-v2-open-big-2` v1 | `open-big-2` | Running | The same with simple specs, `open-10000` onwards |

### What to do next

1. **Fetch and check** both jobs: `artifacts/storygpt-v2/fetch.sh SLUG FOLDER`. Count the kept pairs. Update `ledger.json`.
2. **Leak check:** `python artifacts/storygpt-v2/request_leaks.py OUT.json FILES...` over every open file. Merge the ids into a new drop list with `teacher-5/drop.json`.
3. **Fine-tune data** (Kaggle CPU, no GPU hours). Make `finetune-data-4` like `finetune-data-2`:
   - Kernel sources: `storygpt-v2-data`, `storygpt-v2-teacher`, `storygpt-v2-open-trial` (its latest version is trial 3), `-open-think`, `-open-simple`, `-open-32b`, `-open-big-1` and `-open-big-2`.
   - `helper`: every jsonl with its sha256. `options`: `fit .98`, `passes 8`, `demands 7000`.
   - `sets`: `open-story` (`form story`) and `open-plan` (`form plan`). The private drop list is the new one.
4. **Fine-tune** on two T4s, one arm each, like `small-test-1`:
   - `init_sha256 aa1cb8ba…`, peak rate 2e-4, kernel sources `finetune-data-4` and `storygpt-v2-long`.
   - Scale `total-steps` to the new manifest's rows.
   - About 1 GPU hour. About 1.5 GPU hours should be left until the reset on 26 December.
5. **Measure.** Run the code checks on the 200 dev and 60 tuning requests (`fresh-2/dev.json`, `fresh-1/tuning.json`). Then run blind review 8 like `review7.py`: two new reviewers, 12 real stories and the small-test story arm as baseline. Use `model-last.pt`.
6. **Record** the result in `docs/version-2.md`, the decision page, `.github/README.md` and `assets/results.svg`.
7. **Ask Sumit** about the about-90M from-scratch run (about 13 GPU hours after 26 December). Also ask before a merge to `main`, any demo change, the 120 sealed requests, publishing a model, the TPU branch or an MoE pilot.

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
