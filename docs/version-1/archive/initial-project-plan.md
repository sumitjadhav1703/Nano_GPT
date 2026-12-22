> Archived record. The prompt below documents the original project. Use the [agent handoff](../../agent-handoff.md) for a current continuation prompt.

# TinyVerse GPT
## End-to-end project plan and Codex handoff

**Updated implementation.** The [TinyStories experiment and GPU notebook](../demo-guide.md#original-tinystories-continuation-experiment) superseded the Shakespeare-only release path below. Tiny Shakespeare remains the lecture reference. The later experiment compared 5,000 and 50,000 stories with equal training budgets and added supervised story continuation.

**Goal.** Train a small character-level GPT from random initialization and deploy a public text-completion demo. A recruiter can type a scene opener, see the model continue it, and inspect how next-character predictions become text. The project demonstrates your understanding of the transformer and your own work on training, evaluation, reproducibility, and deployment.

**Recommended stack.** Existing PyTorch transformer → Kaggle GPU notebook → trained checkpoint → CPU-only Streamlit Community Cloud. Use Colab GPU if Kaggle is unavailable. The proposed name is **TinyVerse GPT**. Use **Shakespeare mode** for the first release.

## 1. What is already in your folder

| File | What I verified | How the project will use it |
|---|---|---|
| `gpt.py` | Contains the decoder-only character transformer, causal self-attention, feed-forward and residual blocks, learned positional embeddings, cross-entropy training, and autoregressive sampling. It has six layers, six heads, a 384-wide embedding, and a 256-character context by default. | Preserve byte-for-byte. Reuse its model definitions in a separate import-safe integration. |
| `bigram.py` | Learns next-character probabilities from the current character. | Preserve byte-for-byte. Run it through a separate adapter as the baseline. |
| `input.txt` | 1,115,394 characters and 65 distinct symbols. The contents and embedded source link identify it as the Tiny Shakespeare corpus. | Pin the supplied bytes and use them for the first release. |
| `more.txt` | Looks like a generated sample. Its provenance has not been verified. | Preserve it as a reference. Exclude it from training and evaluation. |
| `README.md` | Identifies Andrej Karpathy’s lecture project and its MIT license. | Keep original credits and add a project overview separately while implementing. Include the applicable upstream license notice before distribution. |

There is no Git metadata or checkpoint in the supplied folder. The app cannot safely import `gpt.py` as it stands. Its top-level code reads the corpus, creates the model, and starts training, with CPU fallback if CUDA is unavailable. Its model methods also read configuration globals such as `device` and `block_size`. Both are integration concerns.

## 2. Build sequence

### A. Freeze the source and create the wrapper

1. Record SHA-256 checksums for all five originals in a manifest. Create the product code in a new sibling directory within this workspace, such as `tinyverse/`. Keep the tutorial files at their current paths. Use an attribution document to identify upstream code and your additions.
2. Build a small, reviewable code-generation step. Parse the pinned trusted files, allowlist only the relevant top-level model classes, and emit a separate import-safe Python module. For GPT, extract `Head`, `MultiHeadAttention`, `FeedFoward`, `Block`, and `GPTLanguageModel`. For the baseline, extract `BigramLanguageModel`. Surround the original class definitions with a factory that binds the expected configuration names. Retain the original class bodies and preserve their ASTs, with source hash and class parity checks. There is no source extraction at app runtime.
3. Keep model configuration, data loading, CLI/UI, checkpointing, and serializers in separate modules. Configure the model before construction, including vocabulary size, context length, and the device used by the existing positional-embedding line. Use a fresh CPU-bound instance for deployment so moving tensors to CPU does not leave a CUDA constant behind.
4. Before a full run, verify the wrapper using a short GPU run that compares the extracted classes against the trusted class definitions with identical weights and inputs. Check causal masking by changing future characters and comparing earlier logits. Confirm importing the app and model adapter triggers no dataset read, training loop, or CUDA requirement. Verify the original file hashes again.

### B. Prepare the data

- **First release.** Use the supplied Tiny Shakespeare file. Read it as UTF-8 and preserve its case, spaces, punctuation and newlines. Freeze contiguous train, validation and test segments. Taking the first blank-line boundary after each of the 90% and 95% positions gives **1,003,857 train**, **55,825 validation**, and **55,712 test** characters. Store boundaries and hashes in the data manifest. This measures performance on held-out text segments from the same corpus. For a stronger generalization claim, build and disclose a separate whole-play split with verified titles.
- Fit the sorted character vocabulary on train only. All 65 supplied symbols occur in the training segment. Persist the exact ordered vocabulary with the checkpoint. Sample windows within each split and shift the targets by one character. Document split, corpus version, and sequence lengths.
- **Optional second release.** For modern story completion, train a separate checkpoint on a deterministic 10,000–25,000-story subset of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), a synthetic English story dataset. Pin its revision, record normalization and selection, separate complete stories across splits, and deduplicate across them. Use held-out stories from the provided validation data to build validation and test subsets if the pinned revision lacks an official test split. Review the dataset terms before redistributing any corpus. Keep this out of the first release.

### C. Train on free cloud GPU

| Run | Suggested starting setup | What it proves |
|---|---|---|
| Smoke | 100–200 optimizer steps on one CUDA GPU | The model batches data, trains, saves, resumes, and generates text. |
| Bigram | Original baseline character model on the same train split and vocabulary | Gives a measurable reference for what one-character context can predict. |
| Primary GPT | 4 layers, 4 heads, width 128, context 128, dropout 0.2, batch 32, AdamW at 3e-4, seed 1337 | Same block and attention logic as the lecture, using about **825,000** trainable parameters. Confirm the actual count with PyTorch. |
| Larger run | Lecture defaults as an optional comparison after the main demo works | Shows how more capacity and context affect quality and latency. |

Start with a **5,000-step budget**, evaluate every 250 steps, and adjust the run budget from measured steps/sec, validation behavior and available quota. Those settings are starting points. If memory is tight, lower batch size first. Hold context and vocabulary fixed when comparing runs unless you explicitly document the difference.

- **Preferred runner.** Check for an authenticated Kaggle MCP and confirm GPU access. No Kaggle MCP was exposed in this planning session. If unavailable during implementation, use the existing authenticated Kaggle CLI or a private notebook with GPU enabled. Kaggle’s CLI supports notebook push, status and output retrieval. Record the accelerator, notebook version and output location. If using Colab, select a GPU runtime and save resumable checkpoints to persistent storage such as Drive during the run.
- **Hard guard.** The training entry point must fail before model construction if CUDA is unavailable. Handle GPU smoke runs, baseline training, and full training in the cloud. Run static source, structure and checksum checks on the Mac only. Inference tests can run on the notebook’s CPU or the hosted CPU.
- Save an atomic resumable `last` artifact and a separate `best` inference artifact selected by validation loss. Persist model and optimizer states, step, run configuration, vocabulary, corpus and source hashes, and RNG states for same-environment resume. Keep the resume artifact private. Publish CPU-loadable weights only plus a small manifest and metrics. Pin the first working Python and PyTorch setup and record the hardware and run time. Export the artifacts before the notebook session ends.

### D. Evaluate and collect resume evidence

1. Freeze a deterministic set of held-out positions. Compare baseline and GPT on the same next-character targets and report mean cross-entropy in nats and **bits per character = cross-entropy / ln(2)**. Exclude context-only and split-boundary targets consistently. Plot training and validation loss, select the checkpoint on validation, and report test metrics for the chosen run.
2. Fix 5–8 prompts and generation seeds before reviewing samples. Include a speaker cue, ordinary prose, and a deliberately ambiguous prefix. Show generated samples and one representative failure, such as repetition or a sharp drop in coherence. Check for unusually long verbatim matches against training text. Preserve samples from the exact published checkpoint.
3. Before release, reproduce load-and-generate in a clean environment. Test vocabulary round-trip, unknown characters, empty input, context limits, exact continuation length, and repeated requests. Use evaluation mode and inference mode. Benchmark a fixed prompt set on the deployed CPU and record cold start separately from warm generation. Target 100 new characters in under five seconds on warm requests, and lower the default length or use a smaller *trained* checkpoint if measured performance misses the target.

### E. Build and deploy the portfolio demo

**On screen:** A prompt box, Shakespeare prompt examples, a 32–160 new-character slider with a default of 100, and a clearly marked generated continuation. Add an optional “How it generates” panel showing prompt characters and token IDs, the number of characters kept in the context window, and the top five predicted next characters with their probabilities. Compute probabilities using the original model’s forward pass. Generate the continuation with the unchanged `generate` method. Report model size, context length, held-out metrics and links to code and experiment notes.

**Inference path:** Prompt → validate characters and encode → load CPU model and stored vocabulary → retain last 128 prompt characters when necessary → predict next-character probabilities → sample and append one character at a time → decode only newly generated characters. Offer an example or a clear message when the prompt is empty or contains unseen characters. For long prompts, tell the user how much context the model sees. Keep output as plain text. Cache one CPU model per process and cap output and concurrent work.

**Hosting:** Push a reviewed project repository with the app entry point, dependency pins and small validated weights. Point Streamlit Community Cloud at that entry point and use a public demo link. Ensure its build and startup paths load the published checkpoint and cannot invoke training. Test the public link in a signed-out window, including a sample request after startup. A sleeping app can be woken by the visitor. Put a short recorded walkthrough and real examples in the README so a recruiter can still see the result immediately. Keep notebook training separate from hosting. The plan calls for no paid compute, hosted model API, database or account system in v1.

## 3. What belongs in the portfolio

- **GitHub:** Source attribution, a diagram, clear setup instructions, the reproducible training notebook, a data manifest, model card, baseline comparison, loss curve, sample generations, and public demo.
- **Interview explanation:** “The input gets split into characters. The model combines token embeddings and positional embeddings, then uses masked attention so it can only see the current and earlier characters. Training predicts the next character at every position. Generation samples one next character and feeds it back in.”
- **Resume bullet after completion:** “Trained and deployed TinyVerse GPT, a character-level transformer built on Andrej Karpathy’s PyTorch lecture implementation. Built a reproducible cloud training pipeline, benchmarked against a bigram baseline, and deployed an interactive next-character prediction demo.”
- **Release standard:** Original hashes match. The cloud run is reproducible. The deployed model generates from the saved checkpoint. The repo reports verified metrics and honest limitations, including small context, corpus imitation, and uneven coherence. Use “text completion” in the demo and résumé.

## 4. Original starter prompt

> Implement the TinyVerse GPT plan in phases within this workspace. Treat the five supplied tutorial files as read-only. Do not edit, rename, move, import as entry points, or execute gpt.py or bigram.py. Preserve their hashes. Reuse their existing model classes without changing attention, masks, embeddings, layer normalization, loss, initialization, or generation. Keep config, data and checkpoint I/O, and web serving outside the original files. Verify class parity before training. If a compatibility problem genuinely requires changes to model logic, report the issue and stop that change until I approve it.
>
> Never train on my Mac, including CPU, MPS, laptop GPU, tiny runs and baseline runs. Check for authenticated Kaggle MCP first. Use the authorized Kaggle CLI or notebook if needed, and free Colab GPU if Kaggle is unavailable. Require CUDA in every training entry point. If neither platform has a free GPU session, preserve the work and stop before training. Run GPU smoke tests, save checkpoints and run evidence to persistent storage, and record actual results. Use the supplied Tiny Shakespeare data for v1 and only load the validated checkpoint for CPU serving. Keep project additions separate, preserve attribution, and use the release criteria in this plan.

## Sources

- [Karpathy’s lecture repository and MIT license declaration](https://github.com/karpathy/ng-video-lecture)
- [Tiny Shakespeare source linked in the supplied code](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)
- [Kaggle notebook CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) and [Kaggle’s official MCP announcement](https://www.kaggle.com/blog/kaggles-official-mcp-server/)
- [Colab GPU availability and limits](https://research.google.com/colaboratory/faq.html)
- [Streamlit Community Cloud free hosting](https://docs.streamlit.io/deploy/streamlit-community-cloud) and [app hibernation](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app#app-hibernation)

This plan was based on a static inspection of the supplied workspace. No model was trained or deployed during planning.
