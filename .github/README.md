![A giant ChatGPT robot says "I predict tokens." A tiny NanoGPT robot on a workbench waves back and says "Me too."](../assets/banner.webp)

# NanoGPT

A small language model, trained from scratch on free GPUs, that is learning to write children's stories. This page tells how far it got, what failed, and what we would try next.

[![Live demo](https://img.shields.io/badge/live_demo-try_it-1d3fbf)](https://nano-gpt-sumitjadhav.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/license-MIT-1d3fbf)](../LICENSE)
[![Python 3.13](https://img.shields.io/badge/python-3.13-1d3fbf)](../requirements-dev.txt)

## What is this?

ChatGPT works by guessing the next small piece of text, over and over. So does this. Ours is just tiny, and it fits on a workbench.

We started with a model that knew nothing. Its weights were random numbers. Then we showed it simple children's stories until it could write its own. All training ran on the free GPUs that Kaggle and Colab give away, and we paid for nothing.

The goal is to ask for a story in plain English, such as *"a bathtub that refuses to be filled, and only laughter can fix it"*, and get back a complete story that makes sense. We are not there yet. We kept a record of every attempt, including the ones that went badly.

## Version 1: learning to spell

The first model has 890,368 parameters, which are the numbers it adjusts while it learns. It uses the code from [Andrej Karpathy's GPT lecture](https://github.com/karpathy/ng-video-lecture) and reads one byte at a time, so roughly one letter at a time. It had to learn spelling before it could learn anything about stories.

Give it "Once upon a time, a fox found" and it carries on:

> **Once upon a time, a fox found** lone little brighty with her seard she very her mom. They unce said they ally enjealhing and are they peept of to their from to

It has the rhythm of a bedtime story, some invented words and no sense at all. This is the model in the live demo, so you can get your own nonsense from it.

[![The NanoGPT demo. The visitor's opening is in bold, and the letters the model was unsure of are marked in yellow.](../assets/demo.png)](https://nano-gpt-sumitjadhav.streamlit.app/)

We then trained it for much longer, on more data, with room for whole stories. In the last test, 0 of 60 were readable. Our mistake was simple: we kept changing the data and never questioned the model. It was too small, and reading letter by letter gave it too many chances to slip. The full list of mistakes is in [the version 1 story](../docs/version-1.md).

## Version 2: learning to tell a story

So we started again and wrote a new model with 33 million parameters, about 37 times bigger. It reads chunks of words instead of single letters. It trained for just under 8 hours on two free GPUs and read 2.8 billion of those chunks, going over its stories five times.

We asked for a story of at least 100 words with this idea: *"A bird takes a sleeping man's tie for her nest, and he kindly lets her keep it."*

> Once upon a time, there was a man with a tie. The man was very tired. He wanted to sleep, but he had to tie his tie first.
>
> While he was sleeping, a little bird came by. The bird saw the tie and thought it was a nest. The bird wanted to live in the tie. So, the bird took the tie and flew away.
>
> The man woke up and saw his tie was gone. He was sad and went to look for it. He found the little bird in a tree. The man asked the bird, "Why did you take my tie?" The bird said, "I needed a new nest. I am sorry." The man smiled and let the bird keep the tie.

Real words, real sentences, a beginning and an end. We picked that one because it is good. This one, about a girl named Martha, shows the usual problem:

> She had a big, red ball. [...] Tom had a small, blue ball. Martha wanted to play with Tom's ball. [...] Martha gave the big, red ball back to Tom. Tom said, "Thank you for giving my ball back."

That was Martha's ball. The model writes smoothly and then loses track of who owns what. On 60 requests it had never seen, 2 stories passed our strict check.

## What we tried next

| Idea | What happened |
|---|---|
| Fine-tune it on new, more varied requests | 3 of 60 passed, against 2 before |
| Let it write a short plan first | 2 of 60. The plan was not the weak part |
| Teach it to copy unusual words, using made-up ones | It copied better, but still 3 of 60 |
| Start from a small ready-made model (SmolLM2) | 1 of 60 |
| Have a bigger model write stories for open requests | At best 38 of 100 were fully correct, too few to learn from |
| Have a bigger model grade the stories | It passed most stories, good or bad |
| Fine-tune it on 9,075 far more varied requests, each with a plan | 2 of 60, against 4 for the earlier fine-tune in the same review. At this size, more variety did not help |

## What we studied and left out

These ideas are popular, but we decided against them here:

| Idea | Why we left it out |
|---|---|
| Mixture of Experts, many small specialists in one model | It helps a model remember more facts. Ours fails at logic |
| Long "thinking" before the answer | It tends to hurt models this small, and it is slow on a free server |
| Training the same model for longer | It had already read about four times the usual amount for its size |
| Learning from rewards or preferences | It strengthens what a model can already do. Ours passed too few stories to learn from |
| Letting the model correct itself | Small models are poor judges of their own work |

The papers and numbers behind each choice are in [the research pages](../docs/research/).

## Where it stands

![Bar chart of story requests passed out of 60. NanoGPT version 2: 3. Qwen3-0.6B: 0. Qwen3-1.7B: 8. Qwen3-4B: 24. Qwen3-14B: 37. The first milestone is 30.](../assets/results.svg)

Among these Qwen3 models, bigger ones did better. The only model we reviewed that passed our first milestone is Qwen3-14B, with 37 of 60 and then 38 of 60 in the next review. **We did not train that one.** It is Alibaba's open model, which we ran in a compressed version.

Our own model writes fluent little stories but rarely follows a new request. On free hardware, we think that is close to its limit. [The decision page](../docs/research/next-steps.md) has the full argument.

---

## Quick start

From here on it gets more technical. You need [uv](https://docs.astral.sh/uv/) and nothing else. A normal laptop is enough, because none of this trains a model.

```bash
git clone https://github.com/sumitjadhav1703/Nano_GPT.git
cd Nano_GPT
```

Run the demo:

```bash
uv run --no-project --python 3.13 --with-requirements requirements-dev.txt streamlit run nanogpt/app.py
```

Run the tests:

```bash
uv run --no-project --python 3.13 --with-requirements requirements-dev.txt python -m unittest discover -s tests
```

The demo uses the version 1 model, which is included in `weights/best.pt`. The version 2 weights are not published.

## How version 2 works

```text
your request
    |
    v
code notes what it can check: length, required words, paragraphs
    |
    v
the model writes several stories
    |
    v
code picks the first one that passes the checks, or the closest
```

| Part | Version 1 | Version 2 |
|---|---|---|
| Parameters | 890,368 | 33,238,784 |
| Shape | 4 layers, 4 heads, width 128 | 10 layers, 8 heads, width 512 |
| Design | Karpathy's lecture decoder | RMSNorm, rotary positions, SwiGLU, QK-norm, tied embeddings |
| Reads | Single bytes | Byte-level BPE with 4,096 tokens |
| Context | 256 bytes | 512 tokens |
| Data | TinyStories | TinyStories V2 and about 15% SimpleStories |
| Training | 3,000 steps | 47,300 steps, 7.95 hours on two T4s |
| Validation loss | 1.765 bits per byte | 1.3068 nats per token |

The two losses use different units and different text, so do not compare them.

## How we check the stories

A story passes only if it follows the request, has a proper ending and meets the length and word rules. For version 2, two reviewers score every story without knowing which model wrote it. We lock their scores before looking at the answers.

We also mix in stories from the datasets, to check the reviewers themselves. In the last review 9 of 12 of those passed, so the test is strict even for good writing. The reviewers are AI models, not people, and that is a real limit of these results. A final set of 120 requests stays sealed until there is a model worth testing on it.

The exact rules are in [the scoring guide](../docs/prompt-to-story.md#release-gate).

## Find your way around

| Path | What is inside |
|---|---|
| [`storygpt/`](../storygpt) | Version 2: model, tokenizer, data, training, writing and checking stories |
| [`nanogpt/`](../nanogpt) | Version 1 and the Streamlit demo |
| [`cloud/`](../cloud) | Scripts for the Kaggle GPU jobs |
| [`tests/`](../tests) | Tests for both versions |
| [`docs/`](../docs/README.md) | Every run, result and research note |
| `gpt.py`, `bigram.py`, `input.txt`, `more.txt`, `README.md` | Karpathy's original lecture files, unchanged. Do not import the two Python files: they start training |

New here? Read [version 1](../docs/version-1.md) for the mistakes, then the [version 2 record](../docs/version-2.md) for the details.

## Future scope

These are ideas, not promises:

- A demo that takes a request and writes the whole story, using Qwen3-14B with our code checks on a free Hugging Face Space
- A bigger model of our own, 90 to 125 million parameters, trained from scratch on a free Kaggle TPU
- Better practice stories, from a stronger helper model or from the pairs we checked one by one
- Longer stories, from 300 to 600 words

## Contributing

Questions, bug reports and ideas are welcome as [issues](https://github.com/sumitjadhav1703/Nano_GPT/issues). For a code change, run the tests first and leave the five lecture files as they are. Training belongs on a free cloud GPU, and our own training scripts refuse to start without one.

## Acknowledgements

Thank you to [Andrej Karpathy](https://karpathy.ai/zero-to-hero.html), whose lecture started this project and whose [nanoGPT](https://github.com/karpathy/nanoGPT) README inspired this page. This is an independent project, and it is not connected to his repository or to OpenAI.

The stories come from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) and [SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories), and Qwen3-14B wrote some extra practice stories. Version 2 follows the [Qwen3](https://arxiv.org/abs/2505.09388) design, and we tested against the Qwen3 and [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) models. Kaggle and Google Colab supplied the GPUs.

## License

[MIT](../LICENSE) for the code in this project. The five lecture files are Andrej Karpathy's, under the MIT license named in the root `README.md`. The datasets keep their own licenses: CDLA-Sharing-1.0 for TinyStories and MIT for SimpleStories.
