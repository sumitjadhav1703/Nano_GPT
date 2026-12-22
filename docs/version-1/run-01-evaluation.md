# Run 1 recovery and evaluation

Run 1 recovery and the continuation release checks are complete. Follow the [agent handoff](../agent-handoff.md) for the current prompt-to-story milestone.

[Kaggle Run 1](https://www.kaggle.com/code/sumit1703/tinyverse-gpt-tinystories-training?scriptVersionId=382784787) completed in 245.2 seconds. Kaggle allocated T4 ×2. The trainer reported one Tesla T4.

```bash
kaggle kernels output sumit1703/tinyverse-gpt-tinystories-training/1 -p artifacts/kaggle-run-01
python3 notebooks/build_evaluation.py --check
```

The download recovered the log and all 34 output files. The private artifact root is `artifacts/kaggle-run-01/tinyverse-run`. It contains the original `data/manifest.json` and `runs/{bigram,gpt-small,gpt-large,sft,smoke}/`. The adjacent `SHA256SUMS` records all 35 file hashes. Keep the split files and optimizer checkpoints private.

The manifest is from TinyStories commit `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` and has SHA-256 `73052d622d91d216b29f111e8ce391b2bb7a19974446e2ce36a29bd1be3a9a82`. All four split hashes and counts matched. The small training split was the exact 5,000-story prefix of the 50,000-story split. The large training, validation, and test splits were disjoint after normalizing story identity.

| Run | Best checkpoint SHA-256 | Saved result |
| --- | --- | --- |
| GPT, 5,000 stories | `3bc4a671714f3c77a238972dc7aaf17f57a10a0c991de894c9ccbf792598d9a7` | 1.853217 test bits per byte |
| GPT, 50,000 stories | `c8135ee33e07787e52fbabe0b13431043c3abf7d85d5abe2aea5a35b07039adf` | 1.846303 test bits per byte |
| Supervised GPT | `0ebb1bce34c8490fcf83f37bd99947a71b27b941a7a9dc1071375bd417d88ffb` | 1.042223 answer-only validation nats |

Bigram scored 6.948945 test bits per byte. The two pretrained GPTs differed by 0.006914 bits per byte in this single-seed run. The training log recorded 66.61 seconds for GPT-small, 67.26 seconds for GPT-large, and 11.69 seconds for SFT. The earlier final-test path overwrote the metrics timing for the pretrained models, so these training durations come from the log.

## Blind comparison

[Private Kaggle evaluation, version 1](https://www.kaggle.com/code/sumit1703/nanogpt-run-1-private-evaluation?scriptVersionId=382885318) completed in 121.7 seconds on 15 December 2026. Strict CPU checkpoint loading, histories, and the SFT parent hash passed on PyTorch 2.11.0. All 21 hashes in its recovery report match the local download. CUDA generation took 48.12 seconds for the intended prompts and 45.83 seconds for the shared instruction template, including subprocess startup.

| Prompt format | Base wins | Ties | SFT wins | Malformed UTF-8, base / SFT | Mostly broken prose, base / SFT |
| --- | --- | --- | --- | --- | --- |
| Intended | 2 | 21 | 7 | 1 / 2 | 30 / 27 |
| Shared instruction template | 0 | 23 | 7 | 0 / 2 | 30 / 27 |

Each row used 30 openings, the same per-opening seeds, and 128 new bytes per candidate. One LLM reviewer scored relevance and coherence from 0 to 2 and subtracted a penalty for intrusive repetition. Scores were recorded before opening either answer key. No candidate reached coherence 2. No case met the severe repetition threshold and no sample had a truncated terminal UTF-8 sequence. The shared-template result shows SFT's lead also appears when the input bytes match. The high tie counts and generally broken prose limit the finding.

For “Mia found a red umbrella beside the empty bus stop.” the base began “It was every could books the snacting funny sip” and SFT began “Lily wjer was very books to play with her lease.” Both lost the opening. The full comparisons, rubric scores, and byte diagnostics are kept under `artifacts/kaggle-evaluation-01/`.

SFT won more comparisons but increased malformed UTF-8 and left 27 of 30 continuations mostly broken. A [separate Kaggle CPU decoder trial](https://www.kaggle.com/code/sumit1703/nanogpt-cpu-decoder-and-serving-trial) compared the lecture sampler with temperature 0.8/top-k 20 on 12 development prompts per checkpoint. For base GPT, both samplers won once and tied 10 times. For SFT, bounded won twice and tied 10 times. No output reached the top coherence score. None contained malformed UTF-8 or a truncated terminal character. This trial did not justify changing the base sampler.

On the trial's x86-64 CPU with PyTorch 2.11.0 and one thread, loading the original base and SFT checkpoint into a new model took 52 and 55 ms respectively in an already initialized Python process. Warm 128-byte generation took 1.29–1.39 s for the base and 1.49–1.60 s for SFT with the lecture sampler. The bounded sampler took 1.31–1.43 s and 1.44–1.54 s respectively. Each range covers two fixed inputs.

## CUDA reliability and 500-step extension

The two initial Kaggle follow-up submissions were queued as scripts because the notebook-type flag was omitted. When Kaggle rejected the corrected submissions at its two-session limit, the CUDA work moved to [free Colab on Tesla T4](https://colab.research.google.com/drive/1nL-Ggo7dkZH3xDTIKxm0KWJYVJQSlFeT). The original Kaggle run was preserved.

The resumed 10-to-20-step smoke and uninterrupted 20-step smoke had identical final parameters and RNG states. The maximum absolute parameter difference was zero. Recorded losses differed by less than 0.000002, so the initial exact loss comparison was replaced with a tolerance while retaining exact tensor and RNG comparisons. The resumed segment ran at 15.938 steps/s with 0.148 s of validation. The uninterrupted run ran at 18.734 steps/s with 0.311 s of validation. Both peaked at 310,224,896 allocated GPU bytes. These short runs include startup variability.

Evaluate-only scored the recovered Run 1 base at 1.846303206 test bits per byte on Colab, matching the archived Kaggle result to six decimals. It preserved the source checkpoint, optimizer state, metrics, and sample hashes. The downloaded evidence lives under `artifacts/colab-reliability-01/`.

The 50,000-story base resumed from the original optimizer at step 2,500 to step 3,000. Validation loss fell from 1.226015 nats at step 2,500 to 1.198340 at step 2,750 and 1.171038 at step 3,000. The 500 steps ran at 31.564 steps/s, used 0.320 s for validation, and peaked at 310,224,896 allocated GPU bytes. The extension's inference checkpoint SHA-256 is `eac1b71e6485e0b28355f0530232e98cacded145422625b826f9fa28bf6f270d`.

The extension won 2 of 12 blind development pairs, lost 1, and tied 9 using the original sampler for both models. One LLM reviewer scored the pairs before unblinding. It marked 11 of the extension's samples and all 12 original samples mostly broken. Both models produced valid UTF-8 on these prompts. The extension was selected for the educational demo based on the lower validation loss and the small blind-review advantage. The app uses the original sampler and explains the quality limits.

## Release

The [public Streamlit demo](https://nano-gpt-sumitjadhav.streamlit.app/) uses Python 3.11 and the 3,000-step base checkpoint at `weights/best.pt`. The [private GitHub repository](https://github.com/sumitjadhav1703/Nano_GPT) contains this inference checkpoint. The test bits per byte above apply to Run 1. The release checkpoint was selected using validation loss and the development prompts.

Two fresh CPU subprocesses on Colab imported PyTorch and the adapter in 1.55–1.93 s and loaded and validated the checkpoint in 57–100 ms. Both used one CPU thread. Across two fixed openings and three warm repeats each, generating 80 new bytes took 0.428–0.696 s. Those times describe the Colab runtime.

For “Once upon a time, a fox found”, the model assigned the space byte `0x20` 91.7% probability. With seed 8209 it sampled “. She said, "I want to go you, what too you have her.” The continuation illustrates the demo's rough grammar. Generation in the interactive app uses a fresh sample.

A signed-out browser request with the same opening and an 80-byte budget returned “a little garden with at the blank with other. Even they kept for the park a cum”. The continuation appeared 1.11 s after the click in that check. The probability table matched the independently computed softmax after rounding. It showed `0x20` at 91.7%, `0x2e` at 3.7%, `0x2c` at 2.0%, `0x21` at 0.6%, and `0x6c` at 0.6%.

## Follow-up verification

The [Kaggle smoke rerun, version 2](https://www.kaggle.com/code/sumit1703/nanogpt-cuda-reliability-smoke) passed on a Tesla T4. The resumed and uninterrupted runs reached step 20 with identical weights and RNG states, and loss differences stayed within 0.000002. The resumed segment ran at 14.357 steps/s. Both runs peaked at 311,273,472 allocated GPU bytes. The evidence lives at `artifacts/kaggle-smoke-02/tinyverse-run/smoke-verification.json`.

The [Kaggle decoder rerun, version 3](https://www.kaggle.com/code/sumit1703/nanogpt-run-1-decoder-trial) verified all 21 input hashes. Its 24-pair CSV, key, and byte diagnostics match the previous CPU trial byte-for-byte. Version 1 of each follow-up displayed Canceled before the replacements were submitted.

GitHub commit `244316e` updated the existing Streamlit deployment automatically. A signed-out 1,280 px desktop check generated by keyboard and reproduced all five reference probabilities in 0.88 s from submit to visible result. At 390 px, the columns stacked without horizontal overflow. Editing the prompt kept the last submitted opening and probabilities visible. The previous 1.11 s measurement also came from a single request, so these timings do not establish a speedup.

## CLI and MCP access

Use the connected Kaggle MCP for submit and status calls and the authenticated Kaggle CLI to retrieve versioned outputs. Set both `kernelType="notebook"` and `hasKernelType=true` on notebook submissions. Keep private artifacts in ignored directories.

Google's official Colab CLI 0.8.1 ran successfully from a temporary `uvx` cache. Runtime discovery via application default credentials found no valid credentials in this environment. The CLI includes its own OAuth client for Google sign-in. After that sign-in, use `colab sessions` to discover runtime access before starting another GPU. The separate hosted Colab MCP is not connected in this session. [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) · [Hosted Colab MCP](https://developers.google.com/colab/api/reference/mcp)
