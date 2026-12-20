# NanoGPT agent handoff

Copy the block below into your next agent. Give it access to the same workspace, including uncommitted changes and private ignored artifacts. A fresh Git checkout alone will lack those files.

```text
Continue NanoGPT in /Users/sumitjadhav/Nano_GPT on codex/prompt-to-story.
Read AGENTS.md, docs/prompt-to-story.md, and this handoff. Check the worktree
with git status --short --branch and preserve existing work. The branch is local
and has uncommitted changes. Do not commit, push, or deploy without authorization.

Build a small GPT that turns an English request into a complete 100–200-word
story. The later goal is 300–600 words. Keep next-byte probabilities internal.
Use the existing hash-checked lecture model adapter. Never import or execute
the lecture scripts directly. Preserve gpt.py, bigram.py, input.txt, more.txt,
and root README.md byte-for-byte. Run every optimizer update on free cloud CUDA.
Prefer Kaggle, with free Colab as fallback. Use two independent roles during
implementation, builder and verifier, with the primary agent handling cloud
submissions and final decisions. The templates are in tooling/codex/.

The corpus, warm-started pretraining, and supervised pairs are complete and
verified. The 60-opening completion review failed, with 0 of 180 outputs
readable. Read the run record before launching anything. Do not rerun those jobs.

The next experiment needs Sumit's decision. The leading hypothesis is that
dropout 0.2 holds back an underfitting 1.05M model. The proposed test continues
the 200M checkpoint in two matched arms, with and without dropout. The 5.26M
profile is the alternative. Run the supervised pilot only from a parent that
produces readable completions. Its frozen budget is in
artifacts/nanogpt-story-v1/sft-pilot-plan.json.

Keep final requests sealed until one supervised finalist and its exact sampler,
checkpoint hash, and output cap are frozen. Use two fresh blind reviewers. The
story release gate requires at least 96 of 120 complete, adherent 100–200-word
stories, at least 70% per stratum, at most six severe repetitions, and zero
malformed UTF-8 outputs. Keep the step-3,000 continuation demo deployed until the
new gate and signed-out serving checks pass. Keep all corpora, optimizer states,
unselected weights, sealed prompts, and blind-review keys private. Record what
you actually verified and update the private ledger and docs after each change.
```

## Verified starting point

- The [whole-story T4 smoke](https://www.kaggle.com/code/sumit1703/nanogpt-story-v1-smoke) passed in 47.617 s. The profile processed 54,692 target bytes per second. The 200M-target run is estimated at 61 minutes of training at that rate. Actual production timing will include full validation and exports.
- Local regression passed 29 tests and all five lecture hashes. The duplicate scan now orders phrases rarest first, with decisions verified against exhaustive comparison.
- Corpus version 2, the 200M-byte pretraining run, and pair version 2 are verified. The [run record](prompt-to-story.md#run-record) has their digests and measurements.
- The blind completion review found 0 of 180 readable outputs. All 180 reached the end marker.
- The [public demo](https://nano-gpt-sumitjadhav.streamlit.app/) retains the earlier step-3,000 release. The [continuation repair trial](open-data-experiment.md#matched-repair-trial) already missed its development gate. Its final set stays sealed.

## Recovery map

All paths in this list are within the workspace. The `artifacts/` entries are intentionally ignored by Git.

- `artifacts/nanogpt-story-v1/ledger.json` records run IDs, SHA-256 digests, and the next action.
- `corpus-output/`, `pretrain-output/`, `completion-output/`, and `sft-output/` in the same milestone directory hold the recovered results.
- `cloud_prepare.py`, `cloud_profile.py`, `cloud_pretrain.py`, `cloud_review.py`, `cloud_instruction.py`, and `cloud_sft.py` are the job wrappers. `cloud_sft.py` has not run. `render-gpu.py` builds a private T4 notebook from a `job.json`.
- `artifacts/nanogpt-story-v1/prompts-dev.json` contains the 60 development requests. Keep `prompts-final.json` out of training, development jobs, and early review. `instruction-embargo.json` contains derived exclusions for corpus preparation. Keep the private prompt-freeze source and embargo outside final blind-review material.
- `notebooks/prepare_story_corpus.py` owns the pretraining corpus and near-duplicate scan. `nanogpt/train_story.py` owns CUDA training and checkpoint generation. `notebooks/prepare_story_instruction.py` owns paired data. `notebooks/review_story_v1.py` owns private blinded export. Use the [run record](prompt-to-story.md) for commands and checkpoint selection.
