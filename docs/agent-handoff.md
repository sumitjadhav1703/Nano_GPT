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

## Resume point, 21 December 2026, after the reviews

The long run is complete and verified. The first blind review passed **2 of 60** development requests, below the milestone of 30. A second review found the main cause: the model answers 17 of 30 requests worded like its training data when guidance is on, but 1 of 60 development requests. The evidence is in [version-2.md](version-2.md).

No job is running. Do not start the long run again. The public demo and the 120 sealed requests are unchanged.

The proposed next step needs Sumit's approval:

1. Build requests in more styles from the existing stories, mainly open premises and plot rules. Keep the embargo and the leak checks. Do not copy development requests or their templates.
2. Fine-tune the current model on them on a free Kaggle GPU, after a small pilot shows a gain.
3. Add guidance to `storygpt/generate.py` with tests, and choose its strength on validation requests.
4. Measure on fresh requests that nobody used for tuning, with the same blind review.

## Where private evidence lives

| Path | Contents |
|---|---|
| `artifacts/storygpt-v2/` | Version 2 ledger, job folders and recovered outputs |
| `artifacts/nanogpt-story-v1/prompts-dev.json` | 60 development requests, for the blind review only |
| `artifacts/nanogpt-story-v1/prompts-final.json` | 120 sealed requests. Do not open |
| `artifacts/nanogpt-story-v1/instruction-embargo.json` | Topic and constraint pairs that must stay out of training data |
| `artifacts/nanogpt-story-v1/ledger.json` | Version 1 runs and hashes |
