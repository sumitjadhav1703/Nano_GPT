# Documentation

Start with the [project README](../.github/README.md) for what NanoGPT is and where it stands. These pages hold the detail.

## Live records

| Page | What it holds |
|---|---|
| [Version 3 plan](version-3.md) | The active work: our own 500M model trained from scratch on the free Kaggle TPU, its gates and run record |
| [Version 2 record](version-2.md) | Task list, design decisions, binding interfaces and the dated run record of every job, review and result |
| [Agent handoff](agent-handoff.md) | The current resume point: what is running, what to do next and the rules that are easy to miss |
| [Scoring rules](prompt-to-story.md) | The request-to-story task and the release gate (the `#release-gate` section is binding) |
| [Version 1 summary](version-1.md) | What the first model was, how it failed and the lessons |

## Research

| Page | Question it answers |
|---|---|
| [Why the story models fail](research/improvement-research.md) | Diagnosis of the failures, sources, the judged list of ideas and the approved plan |
| [Thinking, pretraining and Mixture of Experts](research/thinking-and-pretraining.md) | Can a small model plan or think before it writes? Would more pretraining or an MoE help? |
| [Can the project still succeed?](research/next-steps.md) | Where the limit is, the options that remain and the decision |
| [Teaching the model to follow new requests](research/request-following.md) | The request-following fine-tunes and copying test |
| [Replace the tiny byte model](research/story-quality-research.md) | Why version 1 was replaced and what version 2 changed |
| [Research notes](research/notes/) | Full notes with every figure and link: thinking in small models, pretraining on free hardware, Mixture of Experts, and free teachers and judges, and for version 3 the [architecture and compute](research/notes/v3-architecture.md) and [data](research/notes/v3-data.md) notes |

## Version 1

| Page | What it holds |
|---|---|
| [Demo and run guide](version-1/demo-guide.md) | How the public demo's model was trained, evaluated and deployed |
| [Run 1 evaluation](version-1/run-01-evaluation.md) | Recovery and checksums of the first Kaggle run |
| [3,000-to-4,000-step experiment](version-1/model-improvement.md) | The longer training and its release decision |
| [Open-data experiment](version-1/open-data-experiment.md) | Matched data pilots, answer-only trials and sampler benchmarks |
| [Archive](version-1/archive/) | The original project plan and the last version 1 plan |

## Writing these pages

- Report results as measured, with counts and their sample size, and label estimates.
- Every new run gets a dated section in the version 2 record with its job, hashes and result.
- Keep private data out: corpora, weights, sealed requests, answer keys and reviews stay under `artifacts/`, which Git ignores.
