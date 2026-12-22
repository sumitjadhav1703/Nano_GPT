# Version 1 project plan

> Archived on 20 December 2026. [Version 2](../../version-2.md) replaced this plan. The current instructions are in the root `AGENTS.md`.

This is the active plan for agents in this workspace. Start with the [copy-ready agent handoff](../../agent-handoff.md) and the [prompt-to-story implementation record](../../prompt-to-story.md). The [project guide](../../README.md) maps the workspace. Earlier plans and run notes are in `docs/version-1/archive/`.

## Goal and boundaries

Build and deploy a small GPT that takes a natural-language request and writes a complete English story. The first release targets 100–200 words. A later milestone targets 300–600 words. Keep next-byte probabilities as an internal diagnostic. Credit Andrej Karpathy for the original decoder implementation. Preserve the continuation checkpoints and pipeline as experimental baselines.

- Treat `gpt.py`, `bigram.py`, `input.txt`, `more.txt`, and the root `README.md` as read-only. Preserve their paths and byte hashes. Both Python files start training at import time. Never import or run them directly. Use `nanogpt/model.py`, which verifies the pinned source and loads only the original class definitions. Preserve attention, masks, embeddings, layer normalization, initialization, forward pass, loss implementation and generation in those definitions. Put data, configuration, serialization, serving, and any separate decoding controls in `nanogpt/`. Stop and get Sumit's approval if preserving the original architecture becomes impossible.
- All optimizer steps, including smoke tests, baseline, supervised adaptation, and any reinforcement learning, must run on a free cloud CUDA GPU. Prefer Kaggle and use free Colab if needed. Never train on the Mac via CPU, MPS, or any other local runtime. Keep the existing CUDA guard. Static checks can run locally. Run load tests and benchmarks in cloud compute.
- Use the connected Kaggle MCP if available, then an authorized Kaggle CLI or browser session. The local CLI previously failed to resolve Kaggle. The signed-in browser successfully launched the first run. No paid infrastructure is in scope.

## Codex team workflow

Use two subagents when continuing the implementation. The primary Codex session coordinates the project and owns the final review. Delegate explicitly from this plan. Use `nanogpt_builder` and `nanogpt_verifier` when installed. If the client cannot load the custom definitions, use the built-in `worker` for implementation and a separate built-in `explorer` or `default` for verification. Give each the matching role instructions from `tooling/codex/`. Use the installed client’s model defaults. Keep at most two subagents active and avoid nested delegation.

1. **Primary Codex scopes the work.** Read the latest milestone evidence. Define the expected behavior, files in scope, how it will be verified, and who may submit a cloud run or change deployment state. Give the builder one cohesive milestone. The verifier may read or design tests independently before the change but must verify the finished result. Assign one owner for each file and external write.
2. **Builder implements.** Reuse the current pipeline. Keep changes focused, preserve the original files, and run preliminary checks. Hand off the changed files, commands and results, assumptions, and blockers.
3. **Verifier independently tests.** Use the finished changes and real entry points. Verify the relevant acceptance criteria. Report reproducible findings with severity, file or log location, expected versus observed behavior, and a proposed fix. List checks as passed, failed, blocked, or unrun. Do not patch product code during review.
4. **Primary Codex reviews and improves.** Review the diff, verifier findings, logs and release criteria end to end. Reproduce meaningful defects, mark them open, and fix them directly or assign them back to the builder. Add or run a focused regression check. Have the verifier retest changes that affect correctness, deployment, or performance. Resolve blockers when authorized and continue until acceptance criteria pass or a genuine external blocker remains.
5. **Optimize observed bottlenecks.** Measure first. For training, record same-budget throughput, evaluation overhead, peak GPU memory, and validation behavior. For serving, separate checkpoint startup from warm-generation time and compare fixed prompts and output lengths on the same runtime. Optimize the measured bottleneck within the project constraints, then repeat the original correctness and quality checks. Report before and after measurements and avoid adopting speed changes that regress the required behavior.
6. **Close the milestone.** Record the evidence, open issues with next action, verified artifact paths, and what changed. Before release, verify the original hashes, a signed-out demo request, real model probabilities, and actual training attribution. If the session ends while a remote job runs, save its link, observed status and recovery steps.

### Tools

- Discover configured MCPs and available skills at the start of the relevant phase. Prefer Kaggle MCP for authorized notebook status, runs and outputs, then approved CLI or signed-in browser when needed. Use the GitHub connector or CLI for repository work and browser tooling for the deployed app. Verify provider-specific assumptions with official documentation.
- Use shell and Python for static checks, packaging and targeted tests. Useful skills cover debugging, code review, and verification before completion. Use the code knowledge graph for code relationships when it has an index, and direct file reads when it does not. A tool discovery failure does not require a workflow stop if an approved fallback works.
- Keep credentials out of configuration files, handoffs, logs and published artifacts. A missing connector is not proof a run failed. Verify cloud state directly before launching a duplicate.

### Native agent setup

Codex loads custom project agents from `.codex/agents/` when available. The current workspace session denied writes to `.codex`. Validated templates are in `tooling/codex/`, and the built-in subagent workflow above works without the native files. In a session permitted to write project configuration, place both agent TOMLs under `.codex/agents/` and merge the template's `[agents]` table into `.codex/config.toml` without replacing existing settings. Start a new project session to load the native definitions. [Codex subagent configuration](https://developers.openai.com/codex/subagents)

## Starting point

[Kaggle version 1 logs and output](https://www.kaggle.com/code/sumit1703/tinyverse-gpt-tinystories-training?scriptVersionId=382784787). This private run completed in 245.2 seconds, used one Tesla T4, and pinned TinyStories to `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`. The 10-step checkpoint resumed successfully to step 20. The output was recovered locally under `artifacts/kaggle-run-01/tinyverse-run/`. See the [recovery and evaluation record](../run-01-evaluation.md) for checksums and current status.

**Release verified on 15 December 2026.** The [public demo](https://nano-gpt-sumitjadhav.streamlit.app/) serves the 3,000-step base GPT from the [private project repository](https://github.com/sumitjadhav1703/Nano_GPT). A signed-out request returned a continuation and matched all five reference probabilities. Preference tuning remains deferred.

**Current workbench.** GitHub `main` updates the existing public app. Both corrected Kaggle follow-ups finished. The signed-out desktop and mobile workbench checks and run evidence are in the [release record](../run-01-evaluation.md).

**Continuation evidence.** The [free Colab T4 extension](../model-improvement.md) completed 4,000 steps and reduced fresh held-out loss to 1.671128 bits per byte. In the [open-data experiment](../open-data-experiment.md), mixture pretraining stopped at 720,000 updates under the two-segment rule. The supervised adaptation of the 320,000 endpoint reached 1.170742 final held-out bits per byte and 3 of 30 readable continuations, with three severe repetitions. The sampler and matched punctuation-repair trials also missed their development gates. The demo retains the step-3,000 weights.

**Active experiment.** Work is on `codex/prompt-to-story`. The duplicate scan is fixed, and the corpus, 200M-byte pretraining run, and supervised pairs are verified. The development completion review failed, with 0 of 180 outputs readable. The next experiment needs Sumit's decision. The [prompt-to-story record](../../prompt-to-story.md) has the evidence and release gate.

| Model | Parameters | Steps | Held-out bits per byte ↓ |
|---|---:|---:|---:|
| Bigram, 50,000 stories | 65,536 | 2,500 | 6.948945 |
| GPT, 5,000 stories | 890,368 | 2,500 | 1.853217 |
| GPT, 50,000 stories | 890,368 | 2,500 | 1.846303 |

The two GPT runs used the same architecture, seed, training budget and evaluation positions. The 50,000-story slice contains the 5,000-story slice. Its advantage was small in this single-seed run. The 50,000-story base also completed 400 supervised updates with best answer-only validation loss of 1.042223 nats. That is a different objective from the test scores above. Sample text still contains malformed words and broken sentences. Reinforcement learning remains deferred.

## Historical release priorities

This table records the original continuation backlog. Use the active story experiment above for the next implementation step.

| Priority | Current finding | Smallest useful improvement |
|---|---|---|
| First | The existing job already printed baseline and GPT scores. Its final artifacts were pending at the last check. | Recover Run 1. Verify checkpoint files, dataset hashes, and measured results. Run the existing comparison before using more GPU quota. |
| Next | The notebook embeds copies of the source files and its preparation cell resolves the latest dataset revision when no revision file exists. | Generate the notebook from the source files with one command and verify the embedded copies match. Default reproduction to the Run 1 revision. Keep new dataset revisions explicit and reuse cached data after manifest verification. |
| Next | The current workflow needs a full notebook run for the default cloud path. Final evaluation can rewrite the prior run's session timing. | Add separate smoke, train/resume, and evaluate-only paths using the same entry points. Preserve training metrics and timing when evaluating a saved checkpoint. Verify resume against Run 1 artifacts. |
| Next | `best.pt` and `last.pt` are individually atomic but are published separately. An interruption between writes can mix generations. | Address that failure case with consistent checkpoint metadata or a last-published manifest. Add a focused interruption/resume test before longer jobs. |
| Then | The 10× larger corpus improved this one test by only 0.0069 bits per byte, and generated samples still had broken words. | Compare sampling settings and base versus supervised outputs on fixed prompts. If quality remains weak, resume the best base within the free quota and check validation and generation quality after each extension. |
| Before release | The demo still needs the selected inference artifact and a signed-out check. | Validate checkpoint mode and compatibility, measure cold start and warm generation, and publish one reviewed checkpoint. Keep the public demo focused on story completion and next-byte probabilities. |

Keep the `nanogpt/` runtime flat while it contains only these few modules. Preserve the cloud GPU guard and the original lecture files. Use a small set of focused checks for the adapter hashes, notebook/source sync, split integrity, checkpoint resume, and inference smoke. Let the main session run the final review and delegate substantive implementation and verification. Defer reinforcement learning until the baseline output and evaluation can show whether it helps.

## Continuation experiment reference

1. **Recover and verify the run before launching any training.** Open the Kaggle link and verify the run status and saved Output. Inspect `tinyverse-run/data/manifest.json` and the run directories under `tinyverse-run/runs/`. Collect `best.pt`, `metrics.json`, and `sample.txt` for the GPT variants and supervised run. Confirm that `gpt-large/best.pt` and `sft/best.pt` load in a clean cloud environment as CPU weights. Record hashes and confirm model configuration and corpus revision. Preserve `last.pt` privately for resuming. If finalization failed, inspect the failure and check for recoverable artifacts before rerunning. If a rerun is necessary, use `notebooks/NanoGPT-Kaggle.ipynb` on Kaggle or Colab and the same pinned dataset revision.
2. **Evaluate the existing checkpoints.** Run the following in cloud compute from the project root, replacing the checkpoint paths with the verified output locations if needed.

   ```bash
   python nanogpt/compare.py \
     --base runs/gpt-large/best.pt \
     --sft runs/sft/best.pt \
     --out runs/blind
   ```

   The script produces 30 randomized comparisons and a separate answer key. Keep the reviewer blind to model identity. Score relevance to the opening, coherence, repetition, and invalid UTF-8. Record wins, ties, losses, sample failures, and whether judgments came from a human or an automated rubric. This comparison uses each checkpoint's intended prompt format. To isolate the effect of training from the prompt format, also compare both on the same formatted input and fixed generation settings.
3. **Improve output quality if the initial models fall short.** Begin by comparing the original sampler with a bounded temperature or top-k decoder outside the lecture classes. Keep the baseline sampler available for reproducibility. If the results still fall short, resume the 50,000-story base from its saved optimizer checkpoint with a higher step cap. Check time and validation after shorter extensions before spending more quota. Compare candidates on development prompts and validation, then use a fresh held-out set for a final estimate if the previously published test results influenced tuning. Apply supervised adaptation to the improved base only if the comparison supports it. Use the Kaggle notebook and manifests to record the exact revision, corpus split, settings, steps, GPU and samples.
4. **Treat preference tuning as optional.** If supervised adaptation helps and there is enough useful preference data, consider a small offline DPO experiment using a frozen reference checkpoint. DPO is preference optimization. For an actual reinforcement-learning experiment on Kaggle, choose a measurable task such as generating a requested output format, train with a verifiable reward, and compare it with the supervised baseline on untouched prompts. Check for reward gaming and regressions in coherence. Avoid presenting either experiment as done until measured.
5. **Deploy the selected checkpoint.** Use the existing `nanogpt/app.py` and its adjacent `requirements.txt`. Select the checkpoint based on held-out quality and CPU speed. Put only the reviewed inference artifact at `weights/best.pt` or set `TINYVERSE_CHECKPOINT` to its supported path. Review source attribution and dataset terms before publishing. Keep raw training data and optimizer checkpoints private. Deploy on free Streamlit Community Cloud from the project GitHub repository. Verify that a signed-out visitor can submit a prompt, see a continuation and inspect real model probabilities. Measure cold start and warm response separately. Include a recorded example in the portfolio so the result is visible when the free app sleeps.
6. **Close out with evidence.** Update the project documentation with checkpoint provenance, evaluation table, real sample and failure, demo URL, and reproducible commands. Verify the original hashes still match before calling the work complete. Claim only the stages and results that have been verified.

## Workspace map

| Path | Purpose |
|---|---|
| `nanogpt/model.py` | Hash-checked original model definitions and UTF-8 byte codec |
| `nanogpt/prepare.py` | Pinned TinyStories streaming, deduplication and split manifests |
| `nanogpt/train.py` | CUDA-only benchmark, checkpoint resume and supervised adaptation |
| `notebooks/NanoGPT-Kaggle.ipynb` | Self-contained first-run cloud notebook |
| `nanogpt/compare.py` | Blinded base versus supervised output export |
| `nanogpt/app.py` | CPU Streamlit demo |

## Original file hashes

```text
427c41751495aa0cfff5fd6a13e2b9e803f3dbd3b194456088e40e7ca8a1395a  README.md
3fb0b9134f2d38c63ad1cc1f6a653809cef5932e6186b2f01bb13e65981e5c0f  gpt.py
2bf3bcd6e208a49b671ac7be553e35f2db5ea619f48fdf58386374617f113149  bigram.py
86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed  input.txt
4dfac37ecbc848f158cf82e91e41ce7ea256e5679d449efbacd3f06517689a7b  more.txt
```
