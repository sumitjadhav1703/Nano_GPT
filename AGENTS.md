# NanoGPT project plan

This is the active plan for agents in this workspace. Read the [version 3 plan](docs/version-3.md) first: it is the active work. The [version 2 record](docs/version-2.md) has the earlier task list, the binding interfaces and the run record. [Version 1](docs/version-1.md) explains the earlier attempt and its mistakes. The [project guide](docs/README.md) maps the workspace.

## Goal and boundaries

Build and deploy a small GPT that takes a natural-language request and writes a complete English story of 100–200 words. A later milestone targets 300–600 words.

Sumit approved a fresh start on 20 December 2026. Version 2 uses its own modern decoder in `storygpt/`. The version 1 rule that the model must use the original lecture classes no longer applies.

On 24 December 2026 Sumit approved version 3: our own model of about 500M parameters, trained from random weights on the free Kaggle TPU v5e-8 (JAX, with MaxText as the trainer), then 1B if the results justify it. Kaggle only: no paid services, no free API accounts and no Google TPU Research Cloud.

- Keep `gpt.py`, `bigram.py`, `input.txt`, `more.txt` and the root `README.md` byte for byte. Both Python files start training when imported, so never import or run them. Version 1 code in `nanogpt/` reads them through hash checks and serves the current demo, so leave it working. Credit Andrej Karpathy for the version 1 decoder.
- Run every optimizer step on a free Kaggle accelerator, either a CUDA GPU or, for version 3, the TPU. This includes steps inside tests. Free Colab is the fallback. Never train on the Mac. Checks without an optimizer step can run locally. No paid infrastructure.
- Keep corpora, weights, optimizer states, the embargo, sealed requests and answer keys private under `artifacts/`. Keep credentials out of files, logs and published artifacts.
- Never open `artifacts/nanogpt-story-v1/prompts-final.json` until one final model, sampler and retry limit are frozen and Sumit approves.

## Ask Sumit first

- Merging version 2 into `main`, because `main` updates the public demo. Sumit approved the first merge on 22 December 2026; it changed no demo file. Each later merge needs his approval again.
- Changing the public demo or its weights.
- Opening the 120 sealed requests.
- Starting a long training run, including the version 3 main 500M run, the 1B run and any Mixture of Experts beyond the proxy ablation.
- Publishing a model.

Private Kaggle jobs, and commits and pushes to `v2-story-gpt`, are approved for the version 2 and version 3 plans. For version 3 that covers the TPU speed test, the proxy and ablation runs (about 15 TPU hours), the CPU data builds and the T4 helper data.

## How to work

1. **The primary agent scopes the work**, owns cloud submissions, reviews every diff and makes the final decisions. At most two subagents run at once, without nested delegation. Each file has one writer.
2. **Builders** implement against the interfaces in the version 2 record and write tests first.
3. **Testers are separate from builders.** A test counts only after it has failed on a broken version. A third agent plants realistic bugs, and every critical one must be caught.
4. **Nothing long runs before the rehearsal passes.** That means the local tests, the cloud tests, the data checks, and a kill-and-resume drill with the real training script.
5. **Report results as measured.** Give counts with their sample size. Label estimates. Change one thing at a time when comparing models.
6. **Update the version 3 plan's run record** after each milestone with verified evidence, hashes and links.

Templates for Codex agents are in `tooling/codex/`. Check cloud state before launching a job, so that no job runs twice.

## Release gate

At least 96 of 120 sealed requests must give a complete, adherent 100–200 word story, with at least 70% in each group, at most six severe repetitions and no malformed text. Two blind reviewers score before the key is opened. The first milestone is 30 of 60 development requests. Report the single-attempt rate beside any rate that uses retries. The [full scoring rules](docs/prompt-to-story.md#release-gate) still apply.

## Workspace map

| Path | Purpose |
|---|---|
| `storygpt/` | Version 2: model, trainer, generation, tokenizer, requests and data |
| `cloud/` | Version 2 Kaggle job scripts |
| `tests/test_v2_*.py` | Version 2 local tests |
| `tests/cloud_v2_train.py` | Version 2 tests that need a GPU |
| `nanogpt/`, `notebooks/` | Version 1 code and the current demo |
| `weights/best.pt` | Version 1 demo checkpoint |
| `docs/` | Records, research (`docs/research/`) and the version 1 archive (`docs/version-1/`) |
| `.github/README.md` | The project README that GitHub shows; the root `README.md` is the protected lecture file |
| `artifacts/` | Private data, weights, ledgers and reviews, ignored by Git |

Run all local tests with:

```bash
uv run --no-project --python 3.13 --with-requirements requirements-dev.txt python -m unittest discover -s tests
```

## Original file hashes

```text
427c41751495aa0cfff5fd6a13e2b9e803f3dbd3b194456088e40e7ca8a1395a  README.md
3fb0b9134f2d38c63ad1cc1f6a653809cef5932e6186b2f01bb13e65981e5c0f  gpt.py
2bf3bcd6e208a49b671ac7be553e35f2db5ea619f48fdf58386374617f113149  bigram.py
86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed  input.txt
4dfac37ecbc848f158cf82e91e41ce7ea256e5679d449efbacd3f06517689a7b  more.txt
```
