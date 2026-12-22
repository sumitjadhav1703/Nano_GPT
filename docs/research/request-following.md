# Teaching the model to follow new requests

Version 2 passed 2 of 60 development requests in its first blind review. This page records why, what the research says, and the plan that Sumit approved on 21 December 2026. The measured reviews are in [version-2.md](../version-2.md).

## The problem

| Stories, one attempt each | Passed both reviewers |
|---|---:|
| Requests worded like the training data | 7 of 30 |
| The same requests with guidance | 17 of 30 |
| Open-ended development requests with guidance | 1 of 60 |

Training requests list the events of a story. Open requests leave the events to the model. In a small probe with six new ideas, about 2 of 12 stories worked from the open request, and about 6 of 12 worked when the events were written out. One reader judged the probe, and the difference is not statistically significant. It suggests two faults: the model does not plan events, and it makes logic mistakes even when it gets them.

## What the research says

Four research agents read papers, model cards and documentation. "Checked" means the main agent also read the number in the source.

| Question | Finding | Decision |
|---|---|---|
| Fine-tuning on better requests | [Falcon-H1-Tiny](https://tiiuae-tiny-h1-blogpost.hf.space/), 90M: instruction score 40.8 with fine-tuning after pretraining, 50.1 with 25% instructions in the training mix. Checked | First step |
| Constraint training | [CT0](https://ar5iv.labs.arxiv.org/html/2205.12393), 3B and 11B: one required keyword met in 77.0% of cases after training on such requests, 33.6% before | Train constraints directly |
| Forgetting | CT0: 1% old data kept 98% to 99.8% of old skills | Half old data is safe |
| Requests written from existing texts | [Crab](https://arxiv.org/html/2410.24175v2): 13,500 checked examples raised an 8B model from 31.4 to 46.9 | Let a stronger model write requests, and check each one |
| RLHF | [A 125M model got worse](https://arxiv.org/pdf/2310.16681v1) with 100 human ratings, a 774M model gained. InstructGPT used about 40 labellers | Not now |
| Preference training (DPO) | Falcon-H1-Tiny: 50.1 to 66.1. Checked. [Reinforcement learning sharpens what a model can already do](https://arxiv.org/html/2504.13837v4) | Only after a pass rate of 10% to 20% |
| AI judges | [Small judges miss failures](https://arxiv.org/html/2603.04738): Qwen3-8B scored F1 0.28 on violated constraints | Use code where possible, and calibrate any judge first |
| Batch normalization | Mixed results, for example [perplexity 27.2 against 20.9](https://ar5iv.labs.arxiv.org/html/2003.07845) with layer normalization. It lets words depend on other stories and later words in the batch | No |
| Model size | [TinyStories](https://ar5iv.labs.arxiv.org/html/2305.07759): instruction following depends more on depth, plot more on width. Checked. Scores are nearly flat above about 25M | Add layers only if logic mistakes remain |
| Planning | [Plan-and-Write](https://ar5iv.labs.arxiv.org/html/1811.05701): planned stories were more faithful to the title, 38.5% against 16.3% | Test it against no plan |
| Guidance | [Published gains at a strength of 1.5](https://ar5iv.labs.arxiv.org/html/2306.17806) for small models. Relevance falls at 4 and above | Test 1.25, 1.5 and 2 |

No source tests natural-language story requests on a model near 33M parameters. Every expected gain here is a judgement.

## The plan

1. **Freeze a fair test.** An agent that has seen no outputs, data or old requests writes 120 test requests and 60 tuning requests. Their hashes are recorded before any training data exists.
2. **Improve writing without training.** Add guidance and compare settings on the tuning requests.
3. **Build better data.** Make constraints by code. Let Qwen3 (Apache 2.0) write open requests and event plans from our stories, and new stories for unusual settings. Check every requirement. At least 95 of 100 random pairs must be fully true.
4. **Small training test, about 1 hour.** Compare story only with plan then story. Continue only if at least 9 of 60 pass and the gain is clear.
5. **Main fine-tune, about 3 hours,** from the finished model.
6. **Blind test on the 120 requests.** The goal is 36, which is 30%. The 95% range is about ±9 points.

| Passed of 120 | Next step |
|---|---|
| 60 or more | Propose a demo update to Sumit |
| 36 to 59 | Goal met. One round of learning from its own best stories, then maybe a small DPO run |
| Below 36 | Test with ready-made plans to separate planning from writing. Then improve the plans, or propose more layers |

**Second plan, 22 December 2026.** After step 4 failed, Sumit approved two more small tests: fine-tuning ready-made SmolLM2 models, which are not trained from scratch, and teaching the 33M model to copy with invented words. Both failed their gates (1 and 3 of 60). See the [run record](../version-2.md#ready-made-models-and-copying-test-22-december-2026).

The approval covers the private Kaggle jobs above and one fine-tune of up to 4 hours. Merging to `main`, the public demo, the 120 sealed requests, more layers and any other long run still need Sumit.
