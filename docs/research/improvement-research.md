# Why the story models fail, and what to do next

Written on 22 December 2026, after the [ready-made model and copying tests](../version-2.md#ready-made-models-and-copying-test-22-december-2026). Two research agents read about 30 papers, model cards and technical blogs. The project's own numbers come from the private reviews in `artifacts/storygpt-v2/`. Figures marked "judgement" are estimates, not measurements.

## Where we are

On the 60 open tuning requests, a story passes only if both blind reviewers give full marks for following the request and for the plot, and the code checks pass.

| Model | Passed |
|---|---:|
| Own 33M model, trained from scratch, best version | 3 of 60 |
| SmolLM2-135M and 360M, fine-tuned (not from scratch) | 1 of 60 each |
| SmolLM2-360M, untouched | 1 of 60 |
| Real stories, as a check on the reviewers | 11 of 12 |
| Qwen3-14B helper, on requests of its own kind | 36 of 40 |

## Why the answers are poor

1. **The models copy a pattern; they do not generalize.** The 33M model passes 17 of 30 requests worded like its training data. It passes 1 to 3 of 60 open requests, such as "a bathtub that refuses to be filled; only laughter may solve it".
2. **The new training data was small and narrow.** Only 3,104 of about 7,000 fine-tuning stories were new, and they were built from 71 objects, 72 places and 45 goals. In a [study of instruction variety](https://arxiv.org/abs/2402.10891), models trained on fewer than about 300 different instructions never generalized, and those trained on more than 1,000 always did.
3. **Endings and roles break.** The stricter reviewer gave a full mark for the plot to only 6 to 8 of 60 stories from each fine-tuned model. Roles swap: a girl named Lupe becomes the piglet she is chasing. Keeping track of who is who is a skill that [appears in larger models](https://arxiv.org/html/2310.17191v2), and fine-tuning [strengthens it rather than creating it](https://arxiv.org/abs/2402.14811).
4. **The models are small.** Instruction-following and writing scores rise steeply with size. These are non-thinking scores from the [Qwen3 report](https://arxiv.org/html/2505.09388v1), plus the [SmolLM2 card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct):

   | Model | IFEval | Creative Writing v3 |
   |---|---:|---:|
   | SmolLM2-360M-Instruct | 41.0 | – |
   | Qwen3-0.6B | 54.5 | 28.4 |
   | Qwen3-1.7B | 68.2 | 43.6 |
   | Qwen3-4B | 81.2 | 53.6 |

5. **Copying a teacher's text teaches style, not skill.** Imitation [closes little of the gap](https://arxiv.org/abs/2305.15717) when the student is weaker. Our fine-tuned models learned the length and the simple style, but not the plots.
6. **Our test is too small to rank models.** For 3 of 60 the 95% range is about 2% to 14%, so 1 and 3 of 60 cannot be told apart.

## Would training much longer help?

**Not by itself.** The 33M model has already read 2.8 billion tokens, about 85 per parameter. That is about four times the usual optimum. Its validation loss moved only from 1.3218 to 1.3068 over the last 7,300 steps. Repeating data beyond about four passes [adds little](https://arxiv.org/abs/2305.16264). None of those tokens were requests like the ones we test.

What helps is:
- more varied requests;
- a larger student;
- training that grades the model's own stories.

## Ideas, judged for this project

| Idea | Verdict | Reason |
|---|---|---|
| Use Qwen3-0.6B or 1.7B as the student | **Do** | Apache 2.0, much stronger base, and the same tokenizer as the Qwen3-14B helper, which allows distillation. Quantized, it fits the free CPU demo host (Streamlit allows up to [2.7 GB RAM](https://docs.streamlit.io/knowledge-base/deploy/resource-limits)) |
| 30,000 to 40,000 varied request, plan and story examples from the helper | **Do** | Variety is the [main lever](https://arxiv.org/abs/2410.15226). Writing a plan first gave +14 to +28 points of plot relevance in [Re3](https://arxiv.org/abs/2210.06774) and [DOC](https://arxiv.org/html/2212.10077v3) |
| LoRA fine-tuning on all layers | **Do** | [Matches full fine-tuning](https://thinkingmachines.ai/blog/lora/) on this size of data and [forgets less](https://arxiv.org/abs/2405.09673). Our full fine-tune of SmolLM2 erased what it could do |
| Checklist-graded preference training (DPO) | **Do, after fine-tuning** | The helper grades the student's own stories against a checklist for each request. [RLCF](https://arxiv.org/html/2507.18624v2): InFoBench 78.1 to 84.1 at 7B |
| Pick the first of 4 stories that passes the code checks | **Do** | Judgement: the code checks pass about 75% per story now, so at least one of 4 should pass about 99% of the time. The single-attempt rate is reported beside it |
| A larger fresh test set of 200 requests | **Do first** | Needed to tell models apart |
| On-policy distillation (TRL `GKDTrainer`) | Maybe | Large gains in [MiniLLM](https://arxiv.org/html/2306.08543) and [Thinking Machines' tests](https://thinkingmachines.ai/blog/on-policy-distillation/), but slow on a T4. Only if DPO stalls |
| Reinforcement learning with code rewards (GRPO) | Later, maybe | [IFBench](https://arxiv.org/html/2507.02833v3) shows gains at 8B, but also reward hacking, and code rewards push word counts rather than plots |
| Train the 33M model longer on the same data | No | See above |
| Constrained beam search or NeuroLogic decoding | No | Beam search only, it [costs fluency](https://arxiv.org/html/2504.07081), and the code checks are already the easy part |
| Let the model check and fix its own story | No | Models this small [cannot judge their own work](https://arxiv.org/abs/2404.17140). Our model's own scores barely separate good stories from bad (AUC 0.63) |
| Gemma 3, Llama 3.2, Phi-4-mini | No | Gemma [overflows in fp16 on a T4](https://unsloth.ai/docs/models/tutorials/gemma-3-how-to-run-and-fine-tune). Llama's licence has naming terms and a different tokenizer. Phi-4-mini scores 10.3 on creative writing |

The own 33M model stays as the from-scratch line. It is fine-tuned on the same new data, as a comparison that shows how much of the gap is data and how much is size. **A Qwen3-based model is not trained from scratch, and every result says so.**

## The plan

The approved step-by-step plan is in [agent-handoff.md](../agent-handoff.md):

1. A fresh test set of 200 requests.
2. Measure untouched Qwen3-0.6B, 1.7B, 4B and the 14B helper on it.
3. Generate varied data.
4. Fine-tune with LoRA.
5. Preference training.
6. A final test on the 120 sealed requests, only with Sumit's approval.

## Limits of this research

- No source tests requests like ours on a model under 1B parameters. All expected gains are judgements.
- No measured T4 or TPU speeds were found for these exact jobs. Costs are estimates from similar runs.
- All our reviewers are AI. Their scores match on real stories (11 of 12), but a person should read a sample before the final test.
