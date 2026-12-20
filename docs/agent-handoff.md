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

## Resume point, 20 December 2026

Everything is committed and pushed to `v2-story-gpt`. The long run has **not** started. Two private Kaggle jobs were left going. They need no computer and end on their own within two hours of starting.

| Job | State when paused | Question it answers |
|---|---|---|
| `sumit1703/storygpt-v2-rates` | Running | Is a peak learning rate of 1e-3 or 2e-3 better? |
| `sumit1703/storygpt-v2-planted` | Queued | Do the GPU tests catch 8 planted bugs? |

Continue in this order:

1. Check both with `kaggle kernels status`. Download each result with `kaggle kernels output <job> -p artifacts/storygpt-v2/<rates-1 or planted-1>/output`. Do not push either job again.
2. **Planted bugs:** read `receipt.json`. `ddp_bypassed` must be caught, because only the GPU tests can see it. Close any gap with a new GPU test before the long run. `plain_exit_on_error` and `device_not_selected` were predicted as unsure.
3. **Learning rate:** compare `final_validation.mean_loss` in `lr1e-3/metrics.json` and `lr2e-3/metrics.json`. If 2e-3 wins clearly, test 3e-3 too, because the winner is at the edge. If the two are nearly equal, take 1e-3, the safer choice for a long run.
4. **Long run:** put the rate into `artifacts/storygpt-v2/long-1/job.json`, which is otherwise ready. Run `python3 cloud/render.py artifacts/storygpt-v2/long-1`, then `kaggle kernels push -p artifacts/storygpt-v2/long-1 -t 39600`. The plan Sumit approved covers this one run. At the measured 99,500 tokens per second, 47,300 steps make all five data passes in about 8 hours. Check the GPU quota first: the run needs about 9 hours.
5. Watch the first 30 minutes of its log. The rehearsal had a training loss near 2.65 at step 300 with a peak of 1e-3. Stop the run if it is clearly worse.
6. **Review:** `cloud/write_stories.py` picks the sampler and writes the development stories. It has never been run, so test it before use.

## Where private evidence lives

| Path | Contents |
|---|---|
| `artifacts/storygpt-v2/` | Version 2 ledger, job folders and recovered outputs |
| `artifacts/nanogpt-story-v1/prompts-dev.json` | 60 development requests, for the blind review only |
| `artifacts/nanogpt-story-v1/prompts-final.json` | 120 sealed requests. Do not open |
| `artifacts/nanogpt-story-v1/instruction-embargo.json` | Topic and constraint pairs that must stay out of training data |
| `artifacts/nanogpt-story-v1/ledger.json` | Version 1 runs and hashes |
