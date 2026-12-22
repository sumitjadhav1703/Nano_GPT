# NanoGPT prompt-to-story

The first release will turn an English request such as “Write a story about the sun” into a complete 100–200-word story. The 300–600-word milestone follows once the shorter release works. The public continuation demo retains its step-3,000 checkpoint until the new release gate passes. The [continuation experiments](version-1/open-data-experiment.md) remain prior evidence and controls.

Development is on `codex/prompt-to-story`. Use the [agent handoff](agent-handoff.md) when resuming in another client. The repair trial is closed. The repaired arm produced one readable continuation out of 30, compared with two for the matched control, and the continuation final set remains sealed.

## Data and model

The original trainer used the first line of a story as a prompt and a 256-byte context. A 1,536-byte profile uses the same pinned lecture decoder and byte vocabulary at width 128, four heads, and four layers. Warm-start the profile from the verified 320,000-update mixture endpoint. Copy compatible learned tensors and the first 256 position rows. Leave the extra positions initialized and rebuild causal masks. Verify old-context logits before the first update and keep the new optimizer separate.

Target 200,000 fresh TinyStories and 50,000 fresh English SimpleStories. Keep corpus revisions, exact and near overlap checks, source and group identities, disjoint validation, and attribution in the manifests. The earlier mixture already processed about 2.95 billion byte targets, about 12.1 times its raw training text volume. This ratio measures exposure through sampled windows. Train on complete stories with an end marker and ignored padding. [TinyStories](https://arxiv.org/html/2305.07759) · [SimpleStories](https://arxiv.org/abs/2504.09184) · [Data-constrained scaling](https://arxiv.org/abs/2305.16264)

Use the measured rate from a free T4 resume smoke and 200-update profile to plan committed runs of up to eight hours. Record actual target bytes, peak memory, validation time, export time, and checkpoints at 50M, 100M, and 200M targets. Keep time-based commits and a margin for exporting. Extend only while development loss or complete story output improves. Two intervals with less than 0.005 bits per byte of improvement and no completion gain end that extension.

After pretraining, target 20,000 supervised pairs from TinyStoriesInstruct and checked SimpleStories metadata. Remove source metadata from targets and preserve full endings. Train on the story and terminal marker after the formatted natural-language request. Keep the request masked. Consider the 5.26M profile only if the smaller profile misses the story benchmark and failures justify testing capacity. Compare size profiles from scratch at matched target bytes and the same supervised budget. Keep preference tuning deferred until blind review supplies useful pairs. [TinyStoriesInstruct](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct/commit/ee050ed1f8720795be342921335e821856a2b42e) · [DPO](https://arxiv.org/abs/2305.18290)

## Release gate

Freeze 60 development and 120 sealed final requests spanning topics, character and setting constraints, unseen combinations, and matched contrasts. Check explicit requirements automatically and grade adherence, plot resolution, and repetition blind. Keep the agreed gate of at least 96 of 120 complete and relevant 100–200-word stories, at least 70% per stratum, at most six severe repetitions, and zero malformed UTF-8 outputs. Check signed-out story-only serving and preserve the prior checkpoint for rollback. Keep all optimizer steps on free cloud CUDA and all five lecture files byte-for-byte intact.

For each anonymous answer, score request adherence and plot resolution from 0 to 2. An adherence score of 2 satisfies the central request and its material constraints, 1 follows the central topic but drops a material detail, and 0 ignores or contradicts the premise. A resolution score of 2 delivers a coherent beginning, development, and ending, 1 gives a traceable plot with an incomplete ending, and 0 is incoherent or lacks a plot. Flag severe repetition when repeated phrases, sentences, or events stall or dominate the story. A passing story has both scores of 2, passes its explicit checks, reaches the terminal marker within the word range, and contains valid UTF-8 with no assistant chatter or severe repetition. Record truncated final characters separately. Two independent reviewers submit scores before model identities are revealed. Resolve disagreements on pass criteria while the labels are still anonymous.

## Run record

The private prompt freeze verified 60 development and 120 final requests across five balanced categories, with disjoint groups and seeds. The script excluded 225 archived requests and reproduced both files byte-for-byte. Development SHA-256 is `419b146aa9d01b2d8c3a835cd8e7b7b28cff760f97a0a4e3e8643a0bc2e8bfbd`. Final SHA-256 is `09ad6c63db7e432cc2fe2a5bfc85ec1e17cf5f9f94a7eb9f4756d725571dfbe2`. Neither set is in the corpus or smoke notebook.

The prompt custodian also froze 36 derived topic and constraint exclusions for supervised corpus preparation. The exclusions contain lexical metadata and no benchmark requests. Their SHA-256 is `7c0303538d47fcd8511290d42cf6d0ba978d01d10adf6f2d2723c7ac15f58e17`. The production parser accepted all 36 entries. Keep the metadata private and outside blind-review material.

Independent verification passed four trainer tests, the no-CUDA CLI rejection, and the corpus CLI's split, tamper, generation-group, and overlap fixtures. The corpus prefix filter matched exhaustive 80% Jaccard checks across 5,565 paired cases. The five original lecture hashes matched.

The [private corpus preparation](https://www.kaggle.com/code/sumit1703/nanogpt-story-v1-corpus) ran on CPU as kernel `153027767`, version 1. The recovered logs show 379,500 historical identities indexed by 1,277 seconds. Kaggle then reported `Timeout waiting for execute reply (5400s)` while the training split was inside `PrefixMatches.matches`, rebuilding candidate five-word shingles. The authenticated CLI reported `CANCEL_ACKNOWLEDGED`. Output recovery returned the log and no corpus manifest or receipt. No first 25,000-story training progress marker appeared. The log is at `artifacts/nanogpt-story-v1/corpus-v1-recovery/nanogpt-story-v1-corpus.log` with SHA-256 `cd938d984dca03bfe99e36f1c685e626d6c27a318e71ef160d9daeaeae22d931`. The pulled notebook and input attachment metadata are in `artifacts/nanogpt-story-v1/corpus-v1-notebook/`.

The scan was slow because it ordered five-word phrases by Python's randomized `hash()`. "once upon a time, there" occurs in 41.6% of a 30,000-story TinyStories sample, so some runs put it in most prefixes and rebuilt shingles for tens of thousands of stories per query. `common_grams` now samples phrase counts from every tenth historical story and `PrefixMatches` sorts the rarest phrases first. Any fixed order keeps the prefix filter exact.

The [private CPU profile](https://www.kaggle.com/code/sumit1703/nanogpt-story-v1-profile), version 1, scanned pinned slices against the 379,500-story history. Accepted rows were identical over every row both orders finished, and 8,000 queries containing 1,270 near-duplicates had no disagreement with the exhaustive index. A separate verifier found no disagreement in 648,000 randomized index decisions. The old TinyStories scan stopped at its 900-second cap after 884 rows.

| Source | Order | Rows per second | Full checks per query |
|---|---|---:|---:|
| TinyStories | Hash | 1.0 | 35,138.79 |
| TinyStories | Rarest first | 960.0 | 15.69 |
| SimpleStories | Hash | 155.4 | 173.82 |
| SimpleStories | Rarest first | 2,270.3 | 5.14 |

Peak memory was 4.64 GB. The profile receipt SHA-256 is `027c135bf79fbc1b14490e13a7a95d15443dd73de4313baa4f8dbc6299f2e61a`.

Corpus version 2 completed in 1,817.9 s and met every target, with 200,000 TinyStories and 50,000 SimpleStories for training and 500 validation stories from each source. The local receipt check verified the manifest, validation, and group hashes, and the recovered training split matched its manifest digest. The scan read 541,613 TinyStories training rows and rejected 33 near-duplicates. It skipped 45,211 SimpleStories training rows from blocked generation groups. The manifest SHA-256 is `244fd68a5964fb51def586303848e5776d3bd6e7754f2f239da6165f57b4b20c`. The 60 frozen completion openings have SHA-256 `95c0e0c9ebe613a01b3ce0055fe35baa8c302b7d599fd91048e0d3774670c592`.

[Pretraining](https://www.kaggle.com/code/sumit1703/nanogpt-story-v1-pretrain) version 1 completed on a Tesla T4 in 4,182.7 s. It processed 200,001,183 target bytes at 49,051 per second with 1.02 GB of peak GPU allocation. All 11 recovered files matched the receipt. Validation reached 1.59645 bits per byte at 50M targets, 1.19119 at 100M, and 1.15272 at 200M. The last two evaluations improved by less than 0.002 each.

The [completion review](https://www.kaggle.com/code/sumit1703/nanogpt-story-v1-completion-review) failed. One automated blind reviewer scored 180 completions, and the scores were frozen before the key was opened. The score file SHA-256 is `ca3e585c16e5798bd0bb184a1488c7368e4da85d68b03334bdbff05d8e79e2cb`.

| Measure, of 60 | 50M | 100M | 200M |
|---|---:|---:|---:|
| Reached the end marker | 60 | 60 | 60 |
| Marked and 100 to 200 words | 41 | 48 | 40 |
| Readable | 0 | 0 | 0 |
| Traceable plot with a weak ending | 0 | 0 | 2 |
| Severe repetition | 2 | 6 | 3 |

The model learned story length and endings but not coherent sentences. In the 200M outputs, between 1.3% and 2.8% of words are unknown in each 200-character span up to 1,000 characters, so the failure does not grow with position over that range. Every run so far trained with dropout 0.2. With dropout active, training-batch loss stays close to validation loss, which suggests underfitting. Whether removing dropout helps is untested. The learning rate is constant and each update sees four stories.

The [supervised pairs](https://www.kaggle.com/code/sumit1703/nanogpt-story-v1-pairs) are ready. Version 2 holds 20,000 training and 500 validation pairs, split equally between sources, with manifest SHA-256 `0236cf1435b7fd0eb809eb9b75c1134774773a193c36cfee957a902d52f52d0a`. A separate audit of version 1 found 55 of 60 sampled pairs fully satisfying their request, with no duplicate, group, or embargo violation. It also found two stories with a generated preamble. Version 2 rejects preambles and markdown, and the mechanical checks passed again. The pairs contain no length wording and only 160 requests for specific words, while the development requests state a word range and exact phrases. The supervised pilot has not run. It waits for a readable parent.

The verified smoke finished in 47.617 s. Warm-start logits matched at the legacy lengths. Resuming 10 to 20 updates matched uninterrupted execution in learned weights, RNG states, target counts, and validation history. The 1,536-byte profile measured 640,893 target bytes in 200 updates at 54,692 target bytes per second, with 825,465,344 bytes of peak GPU allocation. One validation pass over 32 fixture stories took 0.127 s. The 200M-byte estimate is 61 minutes of training at the fixture rate. Production timings will include the fresh corpus, full validation, and exports. The smoke receipt SHA-256 is `a501fde6197b5dd9d718733718583dab6ca93287e15ec7c63e26d4ab5aa8cb07`.

The coordinator ran all 25 local tests present at that point with Python 3.11, PyTorch 2.12.1, and Streamlit 1.58.0. A separate verifier confirmed the CLI preflights and replayed the maximum-context fixture. Generation emitted the last target byte and the complete terminal marker with a 1,536-byte model input. The supervised-corpus CLI passed synthetic cases for metadata parsing, lexical embargo, group separation, checksum verification, and rejection of tampered inputs before publication. Production supervised-pair counts and story quality still require the private corpus run and review.

## Reproduce the trainer

Prepare the pretraining corpus on cloud CPU. Use the recovered Run 1 data, earlier mixture and evaluation outputs, and all required private exclusions from the ledger. Kaggle mounts the prepared output read-only in the training job.

```bash
python notebooks/prepare_story_corpus.py --run1 "$RUN1_DATA" \
  --open-corpus "$OPEN_CORPUS" --next-evaluation "$NEXT_EVALUATION" \
  --exclude "$PRIOR_HOLDOUT" --exclude "$CLEANED_TRAIN" --out "$STORY_CORPUS"
```

`nanogpt/train_story.py` expects hash-pinned `train.jsonl` and `validation.jsonl` listed in `manifest.json`. Pretraining rows are JSON strings. Supervised rows are objects with `request` and `story`. The trainer verifies every row fits the byte context after adding the prompt and end marker. It writes compact learned parameters for inference and a separate optimizer and RNG state for resume.

Use the verified source paths and SHA-256 from the private ledger. Run the trainer only inside a free CUDA job.

```bash
python nanogpt/train_story.py --mode pretrain --data "$STORY_CORPUS" \
  --out "$STORY_RUN" --init "$STORY_PARENT" --init-sha256 "$STORY_PARENT_SHA256" \
  --microbatch 2 --accumulate 2 --target-bytes 200000000 --wall-seconds 27900 \
  --eval-every 4000 --checkpoint-seconds 1800 \
  --milestone 50000000 --milestone 100000000 --milestone 200000000
```

To resume, use the same data, profile, batch settings, and committed run directory. Replace the two initialization arguments with `--resume`. The target byte cap is cumulative across the run.

## Review the trained checkpoints

First compare the 50M, 100M, and 200M pretraining checkpoints on the same 60 development openings from the new validation stories. Record a separate count for valid, marked 100–200-word completions and have a reviewer assess plot resolution before opening the key. Then compare the selected pretraining checkpoint and its supervised adaptation on the 60 development requests. Keep the sampler and seed fixed per request. Use the prompt digest, model digests, and output digests from the review receipt to reproduce the comparison.

```bash
python notebooks/review_story_v1.py --phase dev --prompts "$DEVELOPMENT_REQUESTS" \
  --model "base=$STORY_BASE" --model-sha256 "base=$STORY_BASE_SHA256" \
  --model "sft=$STORY_SFT" --model-sha256 "sft=$STORY_SFT_SHA256" \
  --out "$PRIVATE_REVIEW"
```

For pretraining completion diagnostics, pass `--completion-openings` and `--openings-sha256` in place of `--prompts` and provide only pretraining checkpoints. Share `blind-review.csv` with reviewers. Keep `answer-key.json`, `raw.json`, and `metrics.json` private until scoring is frozen. The final runner checks the two approved checkpoint types before reading the frozen requests. Freeze one supervised finalist and its exact SHA-256 before starting the final review against the live step-3,000 baseline.

## Prepare the supervised pilot

`notebooks/prepare_story_instruction.py` accepts the pinned TinyStoriesInstruct text files with `--instruct-train`, `--instruct-validation`, and the corresponding `--instruct-*-sha256` flags. It streams pinned SimpleStories rows and constructs requests using supported metadata. Pass each protected JSONL file with `--protected FILE SHA256`, each protected SimpleStories group list with `--protected-simple-groups FILE SHA256`, and the frozen lexical embargo with `--embargo FILE SHA256`. Record the committed split hashes and request types, and audit a stratified sample of the pairs before training. The held-out request files stay outside preparation and training jobs.

Initialize `nanogpt/train_story.py --mode sft` with the selected pretraining inference checkpoint and its `--init-sha256`. Use a fresh run directory, keep the prompt masked, and compare the result with that unchanged checkpoint on the same 60 development requests. Freeze the pilot budget, validation cadence, and candidate selection rule after recovering the pretraining timings. Open the final set only after selecting one finalist on development evidence.
