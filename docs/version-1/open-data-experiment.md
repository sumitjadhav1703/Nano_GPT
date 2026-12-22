# NanoGPT open-data experiment

The continuation experiments on this page are closed. The active work and next-agent prompt are in the [agent handoff](../agent-handoff.md).

The 4,000-step base improved fresh held-out loss to 1.671128 bits per byte. Both it and the released model produced zero readable, relevant continuations on the previous 30-opening blind review. This experiment measures whether broader story data and answer-only supervised training improve those continuations. The [step-3,000 demo](https://nano-gpt-sumitjadhav.streamlit.app/) keeps its weights until a candidate passes the release gate. [Previous experiment](model-improvement.md)

## Prepared inputs

[Private Kaggle CPU preparation, version 1](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-prepare) completed on 15 December 2026. Preparation took 239.748 seconds. The two training sets contain 250,000 stories each. The control uses TinyStories throughout. The mixture preserves the first 200,000 control stories and adds 50,000 English SimpleStories. The experiment holds out 500 development and 500 final stories per source. Training data, reference stories, and the two starting weights remain private.

The preparation script pinned [TinyStories at `f54c09f`](https://huggingface.co/datasets/roneneldan/TinyStories/blob/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/README.md) and [SimpleStories at `e63b8ad`](https://huggingface.co/datasets/SimpleStories/SimpleStories/commit/e63b8adc3b1a1bdc7cac5b500d150b71346b0628). It excluded previously used stories and used normalized exact and five-word shingle checks for holdout overlap. SimpleStories holdouts excluded sibling stories from training by generation group. The unchanged parent and release files have SHA-256 digests `83bacab475c415023023aa6711d0fee37295e5830b9b196edcc71df7688d373e` and `eac1b71e6485e0b28355f0530232e98cacded145422625b826f9fa28bf6f270d`.

| Frozen input | SHA-256 |
| --- | --- |
| TinyStories-only training manifest | `73ccda8cac463f7e38ba10424fab3819af4d5478e65cb08a64c98275567f0d89` |
| Mixture training manifest | `64372688b6fb4b40891dfcaf9fb81639ba6dda35c5a2b0b33d85aa292b00aea5` |
| Evaluation manifest | `6c1e6288b249ef348904c8c7ab0f4e904f20cae2ad83795ec813f4840213643c` |
| 30 development openings, seeds 2701–2730 | `96a29f7c7f71060ff26b74877ebf58b6576209c156d1312cdbe1c2d9d5a1cad8` |
| 30 final openings, seeds 2801–2830 | `99fdca4ec7d03b2560bee5e3416cbdc99d4ccaa97df8ea81df94b5e63cbbcd19` |

All 60 new openings are distinct from the 72 earlier fixed, development, and final openings. The final openings are stored separately from the pilot notebook sources.

## Execution

The local private evidence directory is `artifacts/nanogpt-open-data/`. It contains frozen configurations, notebook builds, phase receipts, and the review tools. The two pilot arms start from the same step-4,000 weights with new AdamW optimizer state. Segment resumes restore the selected arm's optimizer and random state and reuse the frozen corpus. Every optimizer step requires a free cloud CUDA allocation.

The [Kaggle T4 smoke](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-smoke) passed on PyTorch `2.11.0+cu130`. Its pinned corpus check took 12.29 s. Resuming from step 10 and training uninterrupted to step 20 produced a maximum weight difference of zero and identical sampled-data, CPU, and CUDA random states. The downloaded step-20 archive SHA-256 is `f115729740e6b518a7819e51717a5a19ee26ba412b7417a5b5b2632e0987e57c`. The fixtures also passed cache-leakage rejection, parent-manifest and checkpoint lineage checks, and 128-byte reference scoring with both prompt formats.

The [matched pilots, version 1](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-pilots) completed after 1,135.778 seconds of notebook execution. Each arm completed 20,000 updates and saw 81.92 million target bytes. The downloaded checkpoint generations matched their receipts. Both used the same Tesla T4 configuration and peaked at 311,273,472 allocated bytes. Telemetry for the GPU that performed training showed 93% median utilization, 96% peak utilization, and 581 MiB peak device memory.

| Training corpus | Shared development loss at 20,000 (nats) | Steps/s | Validation seconds |
| --- | ---: | ---: | ---: |
| TinyStories only | 1.064000 | 38.960 | 0.596 |
| TinyStories and SimpleStories | 0.997026 | 38.541 | 0.622 |

The local archives are `pilots/tiny-20000.tar.gz` and `pilots/mixed-20000.tar.gz`. Their SHA-256 digests are `706abd429e1ed792b187dd64ccabbe013d515baa4e8e6e1b222df0b6ec861182` and `0813ff04a389b095f89411cadbca5624874c91bd61f70f66414008f0a7160e23`.

### Pilot decision

An independent LLM scored all 90 samples before the key was opened. It counted a continuation as readable and relevant when both rubric scores were at least 1 out of 2. Pair wins used relevance plus coherence minus severe repetition. No output contained malformed UTF-8. The mixture ended one output with an incomplete UTF-8 character at the byte cutoff.

| Checkpoint | TinyStories dev bits/byte | SimpleStories dev bits/byte | Mean bits/byte | Readable and relevant | Severe repetition | Wins/ties/losses versus step 4,000 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Step-4,000 base | 1.695757 | 2.116639 | 1.906198 | 0/30 | 0/30 | |
| TinyStories-only pilot | 1.278800 | 1.803527 | 1.541164 | 1/30 | 1/30 | 5/23/2 |
| Mixture pilot | 1.326995 | 1.547513 | 1.437254 | 0/30 | 0/30 | 1/28/1 |

The mixture qualified for more pretraining through its 0.468944 mean loss reduction and no regression in severe repetition or malformed UTF-8. The TinyStories-only pilot failed the severe-repetition check. The mixture remains a private candidate. The final prompts and release gate are reserved for the end of the experiment.

### Mixture extension

The [20,000-to-70,000 update segment](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-mixed-70000) finished on a Tesla T4. The 50,000 added updates took 1,322.496 s at 37.807 steps/s. Validation took 1.532 s and peak allocation was 311,273,472 bytes. The downloaded `mixed-70000/mixed-70000.tar.gz` matched its receipt and preserved the full pilot history. Its SHA-256 is `1966983c729b1de765b7e0465d8a4f3ab5afb9b941cb5568fe4ba0aeebb21bea`.

At 70,000, the model reached 0.901439 nats on the shared development split and 1.305002 mean development bits per byte. Blind review found 3/30 readable and relevant continuations, 0 severe repetitions, 0 malformed UTF-8 sequences, and 0 truncated final characters. The 0.132252 bits-per-byte improvement passed the continuation check. The [70,000-to-120,000 update segment](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-mixed-120000) was submitted with the verified 70,000-update optimizer state. Kaggle reported 43 minutes 55 seconds of experiment GPU quota used through the 70,000 checkpoint.

The [120,000-update checkpoint](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-mixed-120000) finished at 0.877689 nats on the shared development split. The 50,000-update segment ran at 38.343 steps/s with 1.505 s of validation. The downloaded archive matched its receipt and preserved all earlier checkpoints' validation history. Its SHA-256 is `4dd005c75bf41a0b13811c8c78043e4aeeac82ece20271b1b1ff4b2be17f20db`.

Mean development loss reached 1.272146 bits per byte, a 0.032856 improvement. Blind review found 2/30 readable and relevant continuations, with zero severe repetitions, malformed UTF-8 sequences, or truncated final characters. The loss improvement justified the [120,000-to-170,000 segment](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-mixed-170000). The 70,000 checkpoint leads on the development readability ranking so far. The experiment used 66 minutes 54 seconds of GPU quota through the 120,000 checkpoint.

At [170,000 updates](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-mixed-170000), mean held-out development loss was 1.252758 bits per byte. The blind score was 3/30 readable and relevant, with zero severe repetition or UTF-8 failures. The checkpoint leads the development ranking because it ties the 70,000 checkpoint on readability and has lower loss. The 50,000 additions averaged 39.348 steps/s and took 1.513 s for validation. The archive `mixed-170000/mixed-170000.tar.gz` matched its receipt and has SHA-256 `eb225fca91146e5af2223f208bc827db90529ff4beb0ffe6dcc12c4b94e26f12`. The [170,000-to-220,000 segment](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-mixed-220000) was submitted after the 0.019389 bits-per-byte improvement. The experiment had used 100 minutes 23 seconds of GPU quota, including the independent data comparison.

The [220,000-update endpoint](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-mixed-220000) became the development leader with 4/30 readable and relevant continuations and zero severe repetition or UTF-8 failures. Its mean held-out development loss was 1.247305 bits per byte, an improvement of 0.005453. The lowest shared development loss during training was 0.854009 nats at 210,000. The 220,000 endpoint scored 0.860496 nats and is the generation used for the blind review and resume. The segment averaged 38.866 steps/s. The verified archive `mixed-220000/mixed-220000.tar.gz` has SHA-256 `4fce6471693b55123ae149b102067c09282689bbae9edb4685199cbab8a0fac0`. The [next segment](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-mixed-270000) resumes at 220,000 and is capped at 270,000. Experiment GPU quota used through 220,000 was 2 hours 3 minutes 9 seconds.

The [270,000-update endpoint](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-mixed-270000) lowered mean development loss to 1.227848 bits per byte, an improvement of 0.019456. The blind reviewer counted 2/30 readable and relevant continuations and zero severe repetitions, malformed UTF-8 sequences, or truncated final characters. The 220,000 endpoint still leads on readability. The segment completed 50,000 updates in 1,307.269 s at 38.248 steps/s, spent 1.523 s on validation, and peaked at 311,273,472 allocated bytes. Its endpoint scored 0.848664 nats. The verified archive `mixed-270000/mixed-270000.tar.gz` has SHA-256 `6dc619dd5902f20c2b9bf955765738f8234a2f43ba7c6580daca77e13f47dd61`. Kaggle counted 2 hours 26 minutes 30 seconds of experiment GPU quota through this segment.

The [270,000-to-320,000 segment](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-mixed-320000) resumed the verified optimizer state on a Tesla T4 at 03:34 UTC on 17 December 2026. Its Kaggle kernel ID is `152728347` and its notebook version is 1.

The 320,000 endpoint scored 1.224581 mean development bits per byte and 5/30 readable and relevant continuations, with one severe repetition and zero malformed or truncated UTF-8 outputs. Readability improved by three over the previous segment, so the 0.003267 loss improvement did not count as a stall. It leads the development ranking. The endpoint validation loss was 0.846880 nats. The segment ran 50,000 updates at 39.764 steps/s, spent 1.494 s on validation, and peaked at 311,273,472 allocated bytes. The verified archive `mixed-320000/mixed-320000.tar.gz` has SHA-256 `e4af6e56bc1aa7bde3d0aac9786d3799ae33653aa8a77f298ba0dcc47939c6e0`. The experiment had used 2 hours 48 minutes 37 seconds of Kaggle GPU quota.

The [320,000-to-370,000 segment](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-mixed-370000) resumed the verified 320,000 state on a free T4 at 03:58 UTC. Its Kaggle kernel ID is `152731778` and its notebook version is 1. The final review runner now requires the nominated checkpoint's SHA-256 before evaluation. An independent verifier accepted the pinned step-4,000 base and both committed checkpoint paths, and rejected 13 invalid or tampered inputs without opening the final prompts.

The 370,000 endpoint matched the committed receipt and preserved the 320,000 history. It reached 1.217827 mean development bits per byte, an improvement of 0.006754. The independent blind reviewer counted 1/30 readable and relevant continuations and one severe repetition. No output had malformed UTF-8 or a truncated final character. The 320,000 endpoint still leads the readability ranking. The 50,000 added updates took 1,288.992 s at 38.790 steps/s. Validation took another 1.509 s. Peak allocated memory was 311,273,472 bytes. GPU 0 showed 94% median and 96% peak utilization across 1,325 samples. Endpoint validation was 0.840008 nats. Archive `mixed-370000/mixed-370000.tar.gz` has SHA-256 `b27cc864a5fd8b882dd06b483012df73afb388ff0c84ad618701259602bf8fae`. Experiment GPU quota use reached 3 hours 11 minutes 23 seconds.

The loss improvement cleared the continuation threshold. The [370,000-to-420,000 segment](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-mixed-420000) resumed the 370,000 optimizer state on a free Tesla T4 at 12:19 UTC on 17 December 2026. Kaggle kernel ID is `152823800`, notebook version 1.

The 420,000 endpoint scored 1.216488 mean development bits per byte, an improvement of 0.001338. Its blind review counted 1/30 readable and relevant continuations and two severe repetitions, with zero malformed or truncated UTF-8 outputs. This was the first stall under the two-segment rule. Training took 1,320.804 s at 37.856 steps/s, with another 1.564 s for validation. GPU 0 showed 95% median and 96% peak utilization. The verified archive `mixed-420000/mixed-420000.tar.gz` has SHA-256 `752ae8a07c0933019c1fd8aa54eba7d1cde1200eabd8c75dea32a0442958d236`. Experiment GPU quota use reached 3 hours 34 minutes 39 seconds.

The [420,000-to-470,000 segment](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-mixed-470000) resumed the verified optimizer state on a free Tesla T4 at 12:45 UTC. Its Kaggle kernel ID is `152828885`, notebook version 1.

The 470,000 endpoint reached 1.207142 mean development bits per byte, an improvement of 0.009346. Blind review found 2/30 readable and relevant continuations and three severe repetitions. No outputs contained malformed UTF-8 or a truncated final character. The loss and readability gains reset the stall count. The 50,000 added updates took 1,294.723 s at 38.618 steps/s. Validation took another 1.555 s, and GPU 0 utilization was 95% median and 96% peak. The endpoint scored 0.834645 nats. Verified archive `mixed-470000/mixed-470000.tar.gz` has SHA-256 `462680c7a5a92b623dda7ca6f17194e28d306dabf547327486ece1ac9838f1a9`. Kaggle counted 3 hours 57 minutes 29 seconds of experiment GPU quota.

The [470,000-to-520,000 segment](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-mixed-520000) resumed the verified optimizer state on a free Tesla T4 at 13:11 UTC. Kaggle kernel ID is `152833806`, notebook version 1.

At 520,000, mean development loss was 1.202187 bits per byte. The 0.004955 improvement and the drop in readability from 2/30 to 1/30 counted as one stall. There were zero severe repetitions and zero malformed or truncated UTF-8 outputs. The 50,000 added updates took 1,303.253 s at 38.366 steps/s. Validation took another 1.525 s. GPU 0 utilization was 96% median and 97% peak. Validation at the endpoint was 0.829424 nats. The verified archive `mixed-520000/mixed-520000.tar.gz` has SHA-256 `112212c864bcf4405a3b39baed9a72a6fcc4d6b4c1092c3d9c84d1df76c491de`. Experiment GPU quota use reached 4 hours 20 minutes 21 seconds.

The [520,000-to-570,000 segment](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-mixed-570000) resumed the verified optimizer state on a free Tesla T4 at 13:40 UTC. Kaggle kernel ID is `152839332`, notebook version 1.

At 570,000, mean development loss rose by 0.008123 to 1.210310 bits per byte. Blind readability rose from 1/30 to 4/30, so the segment reset the stall count. The reviewer found zero severe repetitions, and the raw-byte check found zero malformed or truncated UTF-8 outputs. The segment ran at 38.516 steps/s with 1.535 s of validation, and GPU 0 utilization was 95% median and 96% peak. Endpoint validation was 0.835304 nats. The verified archive `mixed-570000/mixed-570000.tar.gz` has SHA-256 `aec974e0fc00d51093df2a5a9e11fa1da3b53e80262316aa7b4d4d39f77f294d`. Experiment GPU quota use was 4 hours 43 minutes 15 seconds. The 320,000 endpoint still ranked first on readability.

The [570,000-to-620,000 segment](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-mixed-620000) was submitted with the verified 570,000 optimizer state. Its Kaggle kernel ID is `152844426`, notebook version 1.

At 620,000, mean development loss was 1.204131 bits per byte, an improvement of 0.006179. Independent blind review counted 4/30 readable and relevant continuations and one severe repetition. The raw-byte check found zero malformed or truncated UTF-8 outputs. The endpoint scored 0.830699 nats. Training took 1,237.744 s at 40.396 steps/s, and validation took another 1.465 s. GPU 0 logged 95% median and 96% peak utilization. The verified archive `mixed-620000/mixed-620000.tar.gz` has SHA-256 `19961e6bca63f031aea43d0ffd303d1b17457838c21d395ba5fa3610ae4ed39c`. Experiment GPU quota use was 5 hours 5 minutes 6 seconds.

The [620,000-to-670,000 segment](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-mixed-670000) resumed the verified 620,000 optimizer state on a free Tesla T4 at 14:48 UTC. Its Kaggle kernel ID is `152852147`, notebook version 1.

At 670,000, mean development loss reached 1.199303 bits per byte, an improvement of 0.004828. Blind review counted 1/30 readable and relevant continuations, down from 4/30, and one severe repetition. The raw-byte check found zero malformed or truncated UTF-8 outputs. This counted as one stall. The 50,000 added updates took 1,316.097 s at 37.991 steps/s. Validation took another 1.555 s. GPU 0 utilization was 96% median and 97% peak. Endpoint validation was 0.827651 nats. Verified archive `mixed-670000/mixed-670000.tar.gz` has SHA-256 `a15081351880433c1290b1daa2b234230aba867b7855eeab87390f4f9696e5c0`. Experiment GPU quota use was 5 hours 28 minutes 13 seconds.

The [670,000-to-720,000 segment](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-mixed-720000) resumed the verified optimizer state on a free Tesla T4 at 15:13 UTC. Its Kaggle kernel ID is `152857053`, notebook version 1.

At 720,000, mean development loss was 1.194581 bits per byte, a 0.004722 improvement from 670,000. Readability stayed at 1/30. The independent reviewer found zero severe repetitions and the raw-byte check found zero malformed or truncated UTF-8 outputs. This was the second consecutive stall, so mixture pretraining ended at 720,000 updates. The earlier 320,000 endpoint led on readability with 5/30 and was selected as the supervised trial's pretrained parent. Its committed endpoint SHA-256 is `85bea4b2829c7db63014c2a3e2b9b551fb0f623580707daaa1bacd9b95e6db42`.

The last segment added 50,000 updates in 1,383.469 s at 36.141 steps/s. Validation took another 1.578 s, with 311,273,472 peak allocated GPU bytes. GPU 0 utilization was 91% median and 96% peak. Endpoint validation was 0.823751 nats. The verified archive `mixed-720000/mixed-720000.tar.gz` has SHA-256 `959f58d1fa7c523b5c6d320941a4ed762c3c8a370989d27df084d7a9c2301f28`. Kaggle counted 5 hours 52 minutes 55 seconds of experiment GPU quota through the pretraining decision, including the smoke and data-comparison jobs.

### Additional source audits

- English StoryWeaver's pinned `pb-source` mirror had 395 indexed editions, with 394 labeled CC BY 4.0. Screening left 362 preliminary candidates and 808,341 story bytes. The mirror lacks some original-edition credit fields, original catalog requests returned HTTP 403, and the public MCS-350 exports lack a usable edition-level attribution join. The audited mirror therefore supplies no fully verified records for this branch. Even if all candidate editions cleared attribution checks, the 2,973 nonoverlapping windows would cover at most 1,858 updates at a 10% draw rate. [Pratham Books credit policy](https://prathambooks.org/cc/) · [Pinned text mirror](https://github.com/global-asp/pb-source/tree/9ea530dfb0011dd1cbaf42e6ffe74aa3ef5733ed/en) · [MCS-350 paper](https://aclanthology.org/2023.emnlp-main.895/)
- A [Kaggle CPU audit](https://www.kaggle.com/code/sumit1703/nanogpt-cleaned-story-source-audit) of 20,000 cleaned GPT-4 TinyStories rows found 18,909 candidate new records, 1,083 normalized training matches, and eight normalized holdout matches. The source is derived from TinyStories. The candidate count applies only to the screened slice. [Pinned dataset](https://huggingface.co/datasets/karpathy/tinystories-gpt4-clean/tree/0397e27157956705a0260709da3095bb9c43d6a7)
- A heading-based audit of the 1915 Stickney edition identified 140 fables with at least 280 bytes and 115,142 story bytes after stripping illustration markers. The catalog lists US public-domain status. This experiment used the edition for the source audit. The plain-text download digest is `8378c145eff8864e5438f22dd19642ae5a71c085493203c784f691dcf6b6d624`. [Project Gutenberg edition](https://www.gutenberg.org/ebooks/49010)

### Cleaned TinyStories comparison

[Private CPU preparation](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-cleaned-prepare) accepted 25,000 cleaned stories after examining 26,439 rows beyond the source's reserved 20,000 rows. It rejected 1,438 normalized duplicates and one short record. The treatment contains 180,000 original TinyStories, 45,000 SimpleStories, and 25,000 cleaned stories. Its evaluation and validation data match the original mixture. The manifest SHA-256 is `7d020bd40d2a0b817415f9d1668fb1cfe4de66f2545eedd4f96e77bb0a203052`.

The [matched comparison](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-cleaned-pilot) starts from the same 120,000-update checkpoint with new optimizer state in both arms. The original mix is the control. Each arm processes 40.96 million target bytes in 10,000 updates. The 30 additional openings use seeds 2901–2930 and have SHA-256 `d9c5be76ec50cff5a7381f78f4753ef322f06b0ba283e52d7a9a17d044febe9a`. They remain separate from the final evaluation prompts. The main mixture continues under its existing stopping rule.

| Checkpoint | TinyStories dev bits/byte | SimpleStories dev bits/byte | Mean bits/byte | Readable and relevant | Severe repetition | Malformed / truncated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unchanged 120,000 parent | 1.155982 | 1.388311 | 1.272146 | 3/30 | 1/30 | 0/0 |
| Control with 10,000 more updates | 1.149799 | 1.376609 | 1.263204 | 1/30 | 0/30 | 1/1 |
| Cleaned treatment with 10,000 more updates | 1.150389 | 1.391931 | 1.271160 | 2/30 | 0/30 | 0/0 |

The cleaned treatment won four pairs against the control, tied 20, and lost six. Its one additional readable continuation fell short of the three-continuation development threshold. Its held-out loss was higher on both sources. The main run retains the original mixture. Both pilot checkpoint bundles matched their receipts. Training speeds were 38.104 steps/s for the control and 37.360 steps/s for the treatment. Both peaked at 311,273,472 allocated bytes.

### Punctuation encoding audit

One generated continuation from the 220,000 endpoint contains `Iâ€™ll`. The bytes are valid UTF-8 and the existing encoding gate accepts them. A separate scan looked for the Windows-1252 and ISO-8859-1 interpretations of the UTF-8 bytes for curly quotes, en and em dashes, and ellipses. An independent verifier matched both training-file digests to their manifests and reproduced the story counts.

| Frozen training slice | Stories with a matching punctuation sequence |
| --- | ---: |
| TinyStories in the mixture | 11,296/200,000 (5.648%) |
| SimpleStories in the mixture | 0/50,000 |
| Run 1 TinyStories, also the source for supervised examples | 2,751/50,000 (5.502%) |

This audit measures seven punctuation marks and leaves the frozen data and release gate intact. After the supervised trial, a matched follow-up can repair just the observed punctuation sequences, rerun leakage checks on the repaired text, and compare prose quality and punctuation failures against an unchanged control. Compare both on identical held-out targets.

### Answer-only supervised trial

The [private Kaggle trial](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-answer-only) trained both the original step-4,000 base and the selected 320,000-update mixture for 400 answer-only updates on the same Tesla T4. Both arms used Run 1 TinyStories for training and the same 500 held-out TinyStories for validation every 100 steps. The trial compares each adaptation with its unchanged parent under both the shared instruction template and each checkpoint's intended prompt format. Kaggle kernel ID is `152862874`, notebook version 1.

Both arms selected step 400 by answer-only validation. The original-base adaptation reached 1.025398 nats, trained at 32.763 steps/s, and spent 0.601 s on validation. The mixture adaptation reached 0.661603 nats, trained at 35.743 steps/s, and spent 0.594 s on validation. Both peaked at 311,273,472 allocated GPU bytes. Including generation in both prompt formats, the notebook took 297.929 s. The verified archives are `sft/sft4000.tar.gz` (SHA-256 `827bef95884cb0eaf43c1e01594245e381c2092316258e42076193a54a7c85df`) and `sft/sft-long.tar.gz` (SHA-256 `cb67186e55b1ca67de458eb9489c512ab86f75c707de51a5fced492b738651a9`). The receipts link both best checkpoints to the intended parents.

Two independent model reviewers each rated 15 openings in both shuffled sheets before unblinding. All 60 exact cross-format continuation matches received identical ratings. The two development sheets share the same target windows for raw next-byte loss. The final evaluation uses held-out story continuations after each model's serving prompt.

| Checkpoint | Mean dev bits/byte | Shared readable / severe / malformed | Intended readable / severe / malformed |
| --- | ---: | ---: | ---: |
| Released step-3,000 base | 1.986512 | 0 / 0 / 1 | 0 / 0 / 0 |
| Original step-4,000 base | 1.906198 | 0 / 0 / 1 | 0 / 1 / 0 |
| Original base after 400 answer-only updates | 1.928391 | 0 / 0 / 0 | 0 / 0 / 0 |
| Selected 320,000 mixture base | 1.224581 | 2 / 0 / 0 | 3 / 2 / 0 |
| Selected mixture after 400 answer-only updates | 1.249841 | 4 / 1 / 0 | 4 / 1 / 0 |

Each count is out of 30. No continuation ended on a truncated UTF-8 character. The original-base adaptation scored 1 win, 28 ties, and 1 loss under shared formatting and 2 wins, 27 ties, and 1 loss in intended formats. The mixture adaptation scored 13 wins, 12 ties, and 5 losses under shared formatting and 14 wins, 8 ties, and 8 losses in intended formats. The mixture adaptation improved readability in both comparisons, while raw development loss rose by 0.025261 bits per byte. The repeated development assessment of the unchanged mixture base scored 3/30 here and 5/30 during endpoint selection. This reflects judgment variability across review passes on the same prompts.

The mixture adaptation led the intended-format development ranking. Its inference checkpoint at `sft/sft-long/checkpoints/best-37ab7040f7ef44ec98050face4feeef3.pt` has SHA-256 `af9c2ca793ebd6f4837853a87180d0bf5b4bb370616e6e205c79f6373a86c883`. The [private release-gate notebook](https://www.kaggle.com/code/sumit1703/nanogpt-open-story-release-gate) evaluates this single frozen nominee against the step-3,000 release. Its Kaggle kernel ID is `152864561`, notebook version 1.

### Final release decision

The release-gate notebook finished in 55.855 s on a Tesla T4. It compared the two serving formats on 30 untouched openings and scored identical 128-byte continuation targets from 500 untouched stories per source. Verified hashes tied the outputs to the nominated weights, the released weights, the frozen prompts, and the evaluation manifest. A separate model reviewer scored all 60 continuations before the answer key was opened. The coordinator reproduced the gate and rechecked UTF-8 diagnostics directly from all 60 generated byte sequences.

| Measure | Released step-3,000 base | Supervised mixture finalist |
| --- | ---: | ---: |
| Readable and relevant | 0/30 | 3/30 |
| Severe repetition | 2/30 | 3/30 |
| Malformed UTF-8 | 1/30 | 0/30 |
| Truncated final character | 0/30 | 0/30 |
| TinyStories held-out bits/byte | 1.687174 | 0.954463 |
| SimpleStories held-out bits/byte | 2.251348 | 1.387022 |
| Mean held-out bits/byte | 1.969261 | 1.170742 |

The finalist won 19 pairs, tied 10, and lost one by the combined relevance, coherence, and repetition score. It missed the requirement of five additional readable continuations and the requirement that severe repetition stay flat or decrease. The step-3,000 model remains deployed. GitHub `main` retains its public demo checkpoint blob, `2813d0dff1be41c3b393a9d19b9e8587bd64dc59`. CPU startup, warm generation, and signed-out probability checks for the finalist apply only after it passes the quality gate.

On “At the pond, Hari saw a dog pull on a long brown stick,” the finalist wrote “Harie was playing in the park. He gathered the brown sticks and little kids was in the park.” The reviewer counted it as partly relevant and readable. On “Milo had two shells, but his brother wanted the round one,” the model switched to Lily and repeated “Her mom said yes.” These are excerpts from the actual 128-byte outputs.

The private decision is `final/final-review/decision.json`. The frozen score sheet SHA-256 is `a74915d1406e3e3e3d5f9e6418c9766954d6944d4db8fb456af3f5f611fc5689`. Experiment quota use through evaluation was 5 hours 59 minutes 37 seconds. All optimizer steps ran on free Kaggle CUDA.

### Sampler and punctuation-repair experiment

1. Freeze 30 new development openings with seeds 3001–3030, 30 separate final openings with seeds 3101–3130, and 500 new final reference stories per pinned source. Check prior prompts, training data, holdouts, and SimpleStories generation groups for overlap. Keep the final inputs private and out of development reviews.
2. Compare the original sampler and temperature 0.8 with top-k 20 on the same private supervised finalist, with a 128-byte output budget. Advance bounded decoding only with at least three more readable and relevant continuations and no increase in severe repetition or malformed UTF-8.
3. If bounded decoding misses its gate, compare two 400-update answer-only arms from the selected 320,000 checkpoint. Repair only the six observed punctuation misdecodings. Apply the same row exclusions to both arms and validate every 100 updates. Advance the repaired arm only with at least three more readable continuations than the matched control, more than the earlier finalist, and no regression against the control in severe repetition, malformed UTF-8, or development loss.
4. Test one qualifying finalist against the release on fresh openings and the same 128-byte reference targets. Keep the existing thresholds of five more readable continuations and no regression in severe repetition, malformed UTF-8, or mean held-out loss. The user lifted the one-hour cap. Keep GPU use free and use the controlled results to decide whether to run a larger trial. Preference tuning remains deferred.

Private follow-up artifacts use `artifacts/nanogpt-next-review/`. The starting checkpoint hashes and previous release decision were verified before submitting a follow-up run.

The [private holdout preparation](https://www.kaggle.com/code/sumit1703/nanogpt-next-holdout) completed. Both 500-story final splits matched the new manifest, and both development splits remained byte-identical. The verified manifest SHA-256 is `71329163e7c9ca3edc8807dca2a033d211f26a3a2827a9cf99d791a5402eefb9`. The private ledger records both split digests and exclusion counts.

The [private decoder comparison](https://www.kaggle.com/code/sumit1703/nanogpt-next-decoder) was submitted as one Tesla T4 Save & Run All job, kernel ID `152903265`, version 1. It uses the two samplers on the same checkpoint and 30 new development openings. When it completes, recover the review bundle and score the anonymous pairs before reading the answer key. The fresh final set is absent from the notebook sources and attachments. Longer training, if warranted by the development results, can use one background session of up to eight hours with periodic checkpoints. [Kaggle notebook limits](https://www.kaggle.com/docs/notebooks)

#### Decoder result

The notebook finished in 51.635 s on a Tesla T4. The original sampler took 21.818 s for 30 continuations. Bounded decoding took 22.013 s. Both used the same checkpoint and shared one teacher-forced development measurement of 1.249842 bits per byte. An independent model reviewer scored all 60 anonymous outputs before the coordinator opened the randomized key and verified the 128-byte samples.

| Measure | Original sampler | Temperature 0.8, top-k 20 |
| --- | ---: | ---: |
| Readable and relevant | 1/30 | 5/30 |
| Severe repetition | 2/30 | 3/30 |
| Loss of key character, object, or setting | 29/30 | 26/30 |
| Malformed UTF-8 | 0/30 | 0/30 |
| Truncated final character | 0/30 | 0/30 |

Bounded decoding won 12 pairs, tied 13, and lost five by the combined relevance, coherence, and repetition score. It gained four readable continuations and missed the gate because severe repetition increased. For the scarf opening, it generated “Dina was careful and wanted to show it to Dina” and then repeated Dina in a new clause. The 30 final openings remain sealed. The controlled 400-update repair trial below followed this comparison. The decoder result alone gives no evidence that a longer training run would improve readability.

The verified decision is `decoder/sampler-decision.json`. The blind score digest is `798312fcc302ec4f45dea33ba9d9b8a7c71dab00dfa3fe3f2b959ac8a2a5ad49`.

#### Matched repair trial

The [private CPU preparation](https://www.kaggle.com/code/sumit1703/nanogpt-next-repair-prepare) finished in 47.185 s. The two arms kept the same 50,000 stories in the same order, and 2,751 treatment stories received a repair. The control training file matched the original Run 1 digest. The receipt verified nine held-out inputs and recorded zero exclusions in this corpus. Independent CLI fixtures covered exact and near overlap, matching row exclusions, ambiguous repairs, and repeat-export checks. The verified pair receipt SHA-256 is `b02ec33a2d17288d14dac53ce887e384f03cc4a1f60a7ecd9c0aba62f9092c0d`.

The [private repair trial](https://www.kaggle.com/code/sumit1703/nanogpt-next-repair-trial) was submitted as a single background Tesla T4 job, kernel ID `152904771`, version 1. It ran both 400-update arms and exported one three-way development comparison. Both committed archives and the anonymous review were recovered for the prespecified development decision.

Both arms finished in the same 130.393-second T4 notebook. The control and repaired archives matched their receipts, optimizer-step history, parent SHA-256, and validation split. The control reached 0.661603 answer-only nats at step 400. The repaired arm reached 0.661834. The archives in `repair/` hash to `bc0f39cac47d737b183f5fabd4b692ba88711eaa66d7a2379b664863b5ce30c0` and `45ab3593b1083ad3879e0746ffe2fe2ffd76261fe165e22db1ededb36206f63a`, respectively.

| Development measure | Earlier finalist | Control | Repaired |
| --- | ---: | ---: | ---: |
| Readable and relevant | 2/30 | 2/30 | 1/30 |
| Severe repetition | 1/30 | 1/30 | 1/30 |
| Loss of opening context | 29/30 | 29/30 | 29/30 |
| Malformed UTF-8 | 0/30 | 0/30 | 0/30 |
| Truncated final character | 0/30 | 0/30 | 0/30 |
| Mean bits per byte | 1.249842 | 1.249842 | 1.249069 |

The independent reviewer froze all 90 ratings before the key was opened, including consistent ratings for 37 duplicate displays. The repaired arm won three, tied 22, and lost five pairs against each control. In one failure it lost Omar and his pumpkin and repeated “the bug.” The repaired model missed both readability gates. The continuation final set stays sealed. The private decision is `repair/repair-decision.json`. The [prompt-to-story plan](../prompt-to-story.md) starts a separate model and release benchmark around whole stories requested in natural language.
