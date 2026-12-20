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

## Resume point, 21 December 2026

The one approved long run, `sumit1703/storygpt-v2-long`, started at about 00:45 IST on 21 December. It needs no computer. At the rehearsal speed it ends at about 09:00 to 09:30 IST. Kaggle stops it after 11 hours at the latest. **Never push this job again.** A second long run needs Sumit's approval.

At step 140 the training loss was 3.34, with no skipped steps and about 98,000 tokens per second. The rehearsal, with a lower rate, was still at 3.65 at step 160.

Continue in this order:

1. `kaggle kernels status sumit1703/storygpt-v2-long`. If it still runs, read the log with `kaggle kernels logs -f` and wait.
2. When it is complete, download it with `kaggle kernels output sumit1703/storygpt-v2-long -p artifacts/storygpt-v2/long-1/output`. Check every file against `receipt.json`. Expect `stop_reason` `completed` at step 47,300. Look at the validation history for a late rise.
3. If it failed or stopped early, find the cause first. The last two checkpoints allow a resume: `cloud/train.py` takes `"resume": true` with the old job as a kernel source. A resume that finishes the same schedule is part of the same run, but tell Sumit and check the GPU quota first.
4. Choose the sampler and write the development stories with `cloud/write_stories.py`. It passed a local test with a pilot model. Use `model-best.pt`, samplers such as 0.6, 0.7, 0.8 and 1.0 with top-p 0.95, at least 200 selection requests, and 8 attempts. The request file is `artifacts/nanogpt-story-v1/prompts-dev.json`, SHA-256 `419b146aa9d01b2d8c3a835cd8e7b7b28cff760f97a0a4e3e8643a0bc2e8bfbd`.
5. Blind review: `storygpt/review.py` has `export_blind` and `score`. Mix in real validation stories as controls. Two separate reviewers score before anyone opens `key.json`. Report the single-attempt rate beside the rate with retries.
6. Decide from the result on 60: 52 or more, repeat on 60 fresh requests and then ask about the sealed 120. 30 to 51, the milestone is met, so propose a demo update. Below 30, find the main failure type first.

The run uses a peak rate of 2e-3. The evidence for every earlier step is in [version-2.md](version-2.md).

## Where private evidence lives

| Path | Contents |
|---|---|
| `artifacts/storygpt-v2/` | Version 2 ledger, job folders and recovered outputs |
| `artifacts/nanogpt-story-v1/prompts-dev.json` | 60 development requests, for the blind review only |
| `artifacts/nanogpt-story-v1/prompts-final.json` | 120 sealed requests. Do not open |
| `artifacts/nanogpt-story-v1/instruction-embargo.json` | Topic and constraint pairs that must stay out of training data |
| `artifacts/nanogpt-story-v1/ledger.json` | Version 1 runs and hashes |
