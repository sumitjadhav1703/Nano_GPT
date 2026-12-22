# NanoGPT: a small model that writes children's stories on request

NanoGPT is a research project to build and deploy a small language model that takes a plain-English request, such as *"a bathtub that refuses to be filled, and only laughter can fix it, in 100 to 200 words"*, and writes a complete, sensible children's story that does what was asked.

Everything is trained on free cloud GPUs (Kaggle and Colab). Nothing trains on a laptop, and no paid service is used. Every result is measured against private test requests by blind reviewers, and reported as counted.

[**Try the public demo**](https://nano-gpt-sumitjadhav.streamlit.app/). It still runs version 1, which continues a story opening one byte at a time.

## Status

| Version | Model | Result on 60 unseen requests (strict blind review) |
|---|---|---|
| 1 | Karpathy lecture decoder, 1M parameters, bytes | 0 of 60 readable stories |
| 2 | Own 33M decoder trained from scratch on 2.8B tokens | 2 of 60; at most 3 of 60 after request fine-tunes |
| 2 | SmolLM2-360M, fine-tuned | 1 of 60 |
| Reference | Untouched Qwen3 0.6B / 1.7B / 4B / 14B | 0 / 8 / 24 / 37 of 60 (review 6); 4B 21, 14B 38 (review 7) |
| Reference | Untouched Qwen3-4B-2507 / 30B-A3B-2507 | 19 / 26 of 60 (review 7) |
| Reference | Real stories, as a check on the reviewers | 9 of 12 |

The first milestone is 30 of 60. The release gate is 96 of 120 sealed requests.

**What we learned:**
- A model trained from scratch at the size free GPUs allow writes fluent stories. It fails on new requests: plot rules, roles, endings and world logic. Those skills rise steeply with model size.
- Only the untouched Qwen3-14B clears the first milestone. It passes 38 of 60 on a single try, and it is not trained by us.
- Teaching a smaller student fails on data. Every helper we can run for free (Qwen3 14B, 32B and the 2507 releases) writes stories that a careful reader finds fully correct only 20 to 38% of the time. None of them can judge plot logic better than chance.
- Newer releases with much higher published writing scores did no better on our strict review.
- The decision and the remaining options are in [Can the project still succeed?](../docs/research/next-steps.md).

The details are in the [version 2 record](../docs/version-2.md) and [research](../docs/research/).

## How it works

```text
request ──► code reads the demands it can check (length, words, counts, paragraphs)
        ──► model writes a short plan, then the story
        ──► code checks the story; best of several tries
```

- **Model** (`storygpt/model.py`): the Qwen3 decoder design with RMSNorm, rotary positions, SwiGLU and tied embeddings. 33M parameters, width 512, 10 layers, 8 heads, context 512.
- **Tokenizer** (`storygpt/tokenizer.py`): a cased byte-level BPE of 4,096 tokens.
- **Requests and checks** (`storygpt/requests.py`, `storygpt/checks.py`): turn a request into constraints the code can verify, and check a story against them.
- **Training** (`storygpt/train.py`): fp16 mixed precision with loss scaling, resumable checkpoints, data-parallel over two T4s through `torchrun`.
- **Helper data** (`storygpt/teach.py`, `cloud/teacher*.py`): a larger Qwen3 writes request, plan and story triples. Code refuses any answer whose demands do not read back exactly.
- **Evaluation** (`storygpt/review.py`): blind review files, frozen score hashes before the key is opened, and paired tests between models.

## Repository layout

| Path | Contents |
|---|---|
| `storygpt/` | Version 2 library: model, tokenizer, data, requests, checks, generation, training, fine-tuning and helper tasks |
| `cloud/` | Kaggle job scripts: data build, training, fine-tunes, helper data, the size ladder, and the notebook renderer |
| `tests/` | Local tests (`test_v2_*.py` for version 2) and GPU-only tests in `cloud_v2_train.py` |
| `nanogpt/`, `notebooks/`, `weights/` | Version 1 code, the Streamlit demo and its checkpoint |
| `docs/` | [Documentation](../docs/README.md): records, research and the version 1 archive |
| `tooling/codex/` | Agent configuration templates |
| `gpt.py`, `bigram.py`, `input.txt`, `more.txt`, `README.md` | Andrej Karpathy's original lecture files, kept byte for byte; version 1 checks their hashes |
| `artifacts/` | Private corpora, weights, job folders, sealed requests and reviews. Ignored by Git and never published |

## Getting started

These commands need only a CPU and finish in a few minutes. They do not train.

```bash
uv run --no-project --python 3.13 --with-requirements requirements-dev.txt python -m unittest discover -s tests
```

Run the version 1 demo locally:

```bash
uv run --no-project --python 3.11 --with-requirements nanogpt/requirements.txt streamlit run nanogpt/app.py
```

### Running a cloud job

Training and generation run on Kaggle. A job is a private folder under `artifacts/storygpt-v2/` with a `job.json`.

```bash
uv run --no-project --python 3.13 python cloud/render.py artifacts/storygpt-v2/JOB
kaggle kernels push -p artifacts/storygpt-v2/JOB
```

Each job writes a receipt with file hashes. `artifacts/storygpt-v2/fetch.sh` downloads the output and checks the hashes. Check the job's state before launching it, so that nothing runs twice. Kaggle runs at most two GPU jobs at once.

## Rules

- Every optimizer step runs on a free cloud GPU, including steps inside tests.
- The original lecture files stay unchanged. `gpt.py` and `bigram.py` start training when imported, so they are never imported or run.
- Private data stays in `artifacts/`. Credentials stay out of files and logs.
- The 120 sealed test requests stay closed until one final model is frozen and the owner approves.
- Changing the public demo, merging to `main` and starting long runs need the owner's approval.

The full working rules for agents are in [AGENTS.md](../AGENTS.md).

## Credits

- The version 1 decoder and the root lecture files come from [Andrej Karpathy's nanoGPT lecture](https://github.com/karpathy/ng-video-lecture) (MIT).
- Version 2's design follows the [Qwen3](https://arxiv.org/abs/2505.09388) decoder. The helper and student models are Qwen3 (Apache 2.0).
- Story data comes from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (CDLA-Sharing-1.0) and [SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories) (MIT).

This repository has no licence file of its own yet. The lecture files keep their MIT notice in the root `README.md`.
