# NanoGPT 3,000-to-4,000-step experiment

This continuation experiment is complete. For current work on full stories from natural-language requests, use the [agent handoff](../agent-handoff.md).

The 3,000-step release reduced validation loss to 1.171038 nats. A blind review still rated 11 of its 12 development continuations mostly broken. The next experiment asks whether more training time produces readable continuations that follow the opening. The demo keeps the reviewed checkpoint during the experiment.

## Freeze the evaluation before training

1. At TinyStories revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`, collect 500 whole stories from the validation stream. Use the existing normalization and minimum byte length. Reject normalized duplicates against all recovered splits and within the new split. Record the revision, collection order, count, and SHA-256. Keep the corpus private.
2. Write and freeze 30 new story openings. Exclude previous comparison and decoder trial prompts. Give both checkpoints 128 new bytes and the same fixed seed per opening. Use the original sampler.
3. Measure the release checkpoint on the new corpus before training. Use the model adapter and the same seeded next-byte loss path for both checkpoints. Keep the fresh evaluation manifest separate so legacy resume can verify the original training signature.

## Run one bounded CUDA extension

1. Copy the private step-3,000 `best.pt` and `last.pt` into a fresh run directory. Check both against the recovered hashes and verify the original Run 1 dataset manifest. Resume the 50,000-story base to step 3,500 on free Kaggle or Colab CUDA. Preserve the decoder, context, optimizer state, batch size, and validation sampling seed.
2. Stop at 3,500 if validation loss has worsened against the step-3,000 baseline on the same runtime. Otherwise resume to 4,000. Select the best checkpoint by the original validation split, then score that selection on the fresh corpus. Record throughput, validation time, peak allocated GPU memory, and provider run links.

## Decide from the paired results

Score each continuation blind on relevance and coherence from 0 to 2 and flag severe repetition. A readable, relevant continuation needs at least 1 on both scales. Inspect invalid UTF-8 before replacement decoding. Record reviewer type, wins, ties, losses, and sample failures.

Promote a candidate only if it produces at least five more readable, relevant continuations out of 30, raises neither malformed UTF-8 nor severe repetition, and matches or lowers fresh held-out bits per byte. Recheck warm CPU generation and the signed-out demo before publishing one reviewed inference checkpoint. Keep the current release if the candidate misses the gate. Review its failures before choosing a further training or adaptation objective.

## Colab run on 15 December 2026

The official CLI allocated `nanogpt-extension-4000` (`gpu-t4-s-ft-ass1c0-1pvrlys873xgj`) as a standard Tesla T4. PyTorch `2.14.1+cu130` placed a probe on `cuda:0`. The account had 0.00 paid compute units before allocation and before training. The active assignment showed an aggregate rate of 1.32 units per hour. The CLI reports assignment rate separately from paid balance. [Colab CLI runtime options](https://github.com/googlecolab/google-colab-cli/blob/main/docs/01_session_management.md) · [Usage fields](https://github.com/googlecolab/google-colab-cli/blob/main/docs/04_automation_and_utility.md#5-compute-unit-usage-colab-usage)

The freeze used the first 500 eligible new stories in pinned validation stream order. All 500 passed the normalization, length, and disjointness checks against all four recovered splits. The 30 openings were distinct from the 42 earlier fixed and development openings. Before training, the baseline archive captured all 30 original-sampler continuations at 128 bytes, with seeds 1901–1930. The CLI timed out after a 30-second output silence during the freeze. The kernel completed and the archive was recovered from the same runtime before training. Later commands used a longer output timeout.

| Step | Original validation (nats) |
| ---: | ---: |
| 3,000 | 1.171037808 |
| 3,250 | 1.157179259 |
| 3,500 | 1.133386344 |
| 3,750 | 1.117619760 |
| 4,000 | 1.104265869 |

The step-3,500 gate passed. The committed pair was downloaded and its hash checked before resuming. Step 4,000 was the lowest original-validation loss. Each 500-step segment processed 2,048,000 next-byte training targets.

| Segment | Training seconds | Steps/s | Validation seconds | Peak CUDA allocation |
| --- | ---: | ---: | ---: | ---: |
| 3,001–3,500 | 15.703 | 31.841 | 0.368 | 310,224,896 bytes |
| 3,501–4,000 | 15.773 | 31.700 | 0.348 | 310,224,896 bytes |

The step-3,000 baseline took 0.684 s on the original validation split and 0.160 s on the fresh split. These timings measure the seeded evaluator. They exclude checkpoint loading and continuation generation.

### Promotion decision

The [public demo](https://nano-gpt-sumitjadhav.streamlit.app/) keeps the step-3,000 weights. Step 4,000 passed the loss and regression checks and missed the required prose gain. Candidate CPU serving and signed-out promotion checks were skipped after rejection.

| Measure | Release, step 3,000 | Candidate, step 4,000 |
| --- | ---: | ---: |
| Fresh held-out bits per byte | 1.764546448 | 1.671128224 |
| Readable and relevant | 0/30 | 0/30 |
| Relevant fragments, including broken prose | 3/30 | 2/30 |
| Severe repetition | 0/30 | 0/30 |
| Malformed UTF-8 | 1/30 | 0/30 |
| Truncated final UTF-8 character | 0/30 | 1/30 |
| Pair wins | 2 | 1 |

The independent LLM reviewer saved all ratings before unblinding. The pair score was relevance plus coherence minus severe repetition. There were 27 ties. All 60 continuations scored 0 on coherence. The candidate's single terminal truncation was a one-byte fragment at the 128-byte cutoff. Byte diagnostics distinguish it from malformed content inside the continuation. The candidate's fresh evaluation took 0.332 s.

For “The baker's daughter left a warm roll for the night watchman.” the release began `He was e� with its books to don't play.` The candidate began `He was excited to see the door, a place walking rain move thing`. The candidate won this pair on relevance, but neither continuation earned a passing coherence score.

### Reproduction and private evidence

Run the [extension runner](../../notebooks/run_extension.py) on the allocated Colab T4. Set `DATA`, `BASELINE`, `EVIDENCE`, and `RUN` to separate private directories. `BASELINE` holds the verified step-3,000 pair. Only copy it to a fresh `RUN` after the freeze succeeds. Download and hash-check the committed pair and metrics after each training cap. Verify `stage-3500.json` has `accepted: true` and its `resume_sha256` matches the committed `last` before running the second segment.

```bash
python notebooks/run_extension.py --data "$DATA" --baseline "$BASELINE" --out "$EVIDENCE" freeze
cp -R "$BASELINE" "$RUN"
python nanogpt/train.py --data "$DATA" --out "$RUN" --mode gpt --size large --steps 3500 --eval-every 250 --resume
python notebooks/run_extension.py --data "$DATA" --baseline "$BASELINE" --out "$EVIDENCE" gate3500 --run "$RUN"
# Continue only after verifying and downloading the committed step-3,500 pair.
python nanogpt/train.py --data "$DATA" --out "$RUN" --mode gpt --size large --steps 4000 --eval-every 250 --resume
python notebooks/run_extension.py --data "$DATA" --baseline "$BASELINE" --out "$EVIDENCE" compare --run "$RUN"
```

Verified downloads are under `artifacts/nanogpt-extension-4000/`. Each stage directory contains metrics, a `checkpoint.json` pointer, and its matching `run/checkpoints/` files. The CLI session was terminated after both downloads. The final check returned zero active assignments, a 0.00/hr rate, and a 0.00 paid-unit balance. This CLI experiment has an assignment ID and local receipts instead of a saved notebook version.

| Artifact | SHA-256 |
| --- | --- |
| `baseline/evidence/fresh-validation.jsonl` | `d322603b0f298f34f13da01314f02a76406919827ed32ce82538ec62fdcf29f3` |
| `baseline/evidence/fresh-manifest.json` | `90fc37e8d56e9c76c850daebba7ecc4badfc32b71f858d1bcfa005fbe1103e5f` |
| `baseline/evidence/prompts.json` | `f0cd33990806ef630bc5c5be98bfe13aa125181458687a4659b28fb553050a0a` |
| `3500/run/checkpoints/best-0630c6aecd754badb3e0172acb0b13b0.pt` | `af641032db372c2d1b946508236157cd81e651bd7b6739261c0621e06bb8ec09` |
| `3500/run/checkpoints/last-0630c6aecd754badb3e0172acb0b13b0.pt` | `39cd895af0ddface61db9355f9a4a868466a3001147de5ae7495adba709f448e` |
| `4000/run/checkpoints/best-d9d4fafb26464857ab1bc98d5fdc4fd1.pt` | `83bacab475c415023023aa6711d0fee37295e5830b9b196edcc71df7688d373e` |
| `4000/run/checkpoints/last-d9d4fafb26464857ab1bc98d5fdc4fd1.pt` | `f6d0659929082a52341bb3a787af16be550f85c4bbaa2157248b11fa95f480db` |
| `4000/evidence/blind-review.csv` | `db291bc155aeacfe66f0615f7a2597f9f9073644c333c822bd83059ec7b5d5f6` |
| `blind-scores.csv` | `9b9ecd2caaa40c8fab60d3964c4292fbcf8c97fb6560cb8f417cfb4a702a8c9b` |
| Live `weights/best.pt` | `eac1b71e6485e0b28355f0530232e98cacded145422625b826f9fa28bf6f270d` |

The archives `nanogpt-3500.tar.gz` and `nanogpt-4000.tar.gz` matched the respective remote hashes `74f39a302f6359f5accf18202a935d14337246c063f2abffb61fa81f2f104be4` and `34d95a44029ac763a1df75b5aa203549d907f71e48cf86404ad2551d934ae8dc0`. `promotion-decision.json` records the comparison and all four gate outcomes. The one-second `nvidia-smi` samples reached 84% and 85% utilization in the two segments and 597 MiB device memory in both. PyTorch's allocated-memory metric measures the trainer process separately.

Both notebook source checks, the Run 1 cache check, the two checkpoint unit tests, and the five original lecture hashes passed. Seven independent runner fixtures exercised holdout isolation and replay, tamper and runtime mismatch detection, the step-3,500 stop, blinded export and UTF-8 diagnostics, and resume history validation. The local CLI invocation refused execution without a CUDA T4 and produced no evidence directory. All 1,000 optimizer steps ran on Colab.

## Historical follow-up plan from the Colab extension

The [open-data experiment](open-data-experiment.md) implements this supervised comparison as part of a broader pretraining trial. Its final review kept the step-3,000 weights on the demo.

Run one answer-only supervised continuation trial from the private step-4,000 base. Its fresh loss improved by 0.093418 bits per byte while readable prose stayed at 0/30. Test whether adapting the continuation objective helps before spending another budget on base training.

1. Freeze a development set and 30 untouched final openings distinct from all earlier prompts. Use only the original train-large split for supervision. Reserve a new pinned and disjoint story slice for final byte loss. Keep this run's holdout and prompts for error analysis.
2. Run up to 400 SFT updates on free CUDA with the existing adapter and answer mask. Validate every 100 updates and select by answer-only validation. Save the step-4,000 parent hash with the SFT metrics. The step-4,000 base remains a fixed control.
3. On the same formatted input, compare base and SFT to isolate the training effect. Also compare each model in its intended format to measure the impact on the demo. Keep sampling settings and budgets fixed, collect blinded relevance and coherence ratings, and count repetition and UTF-8 failures. Report common-target byte loss separately from answer-only validation.
4. Use the existing release gate against the live step-3,000 model before changing weights. If the adaptation misses the gate, inspect loss of the opening, broken syntax, and unrelated characters before selecting another objective. Defer preference tuning until the model generates enough readable pairs for meaningful preferences.
