# Next NanoGPT model experiment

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
