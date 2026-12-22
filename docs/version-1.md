# Version 1: what we built, what failed, and what we learned

This is the history of the first version of NanoGPT, from December 2026. It is kept because the mistakes explain the design of [version 2](version-2.md).

**In short:** version 1 trained a very small GPT that reads one byte at a time. After many experiments and about 3 billion bytes of training, it could produce text with the length and shape of a children's story, but not readable sentences. On the last test, 0 of 60 stories were readable. The main mistake was testing data and training length again and again while never testing the model's size, its tokenizer or its training recipe.

## What version 1 was

| Part | Version 1 |
|---|---|
| Model | The decoder from [Andrej Karpathy's GPT lecture](https://github.com/karpathy/ng-video-lecture), with its classes unchanged |
| Size | 890,368 parameters with a 256-byte context, later 1,054,208 with 1,536 bytes |
| Shape | Width 128, 4 layers, 4 heads |
| Input | Single bytes, so a 256-entry vocabulary |
| Training | AdamW, constant learning rate 3e-4, dropout 0.2, 32-bit precision, one GPU |
| Data | TinyStories, later mixed with SimpleStories |
| Hardware | Free Kaggle and Colab T4 GPUs |

The first goal was to continue a story opening. The later goal was to write a complete 100–200 word story from a request. Version 1 never reached the second goal. No model was ever trained on requests for full stories.

## Timeline and results

Lower bits per byte is better. Numbers in different groups use different test text, so compare them only within a group.

| Stage | Result | Group |
|---|---|---|
| Bigram baseline | 6.949 bits per byte | A |
| GPT on 5,000 stories, 2,500 steps | 1.853 | A |
| GPT on 50,000 stories, 2,500 steps | 1.846. Ten times more data gained almost nothing at this length | A |
| Continued to 3,000 steps. This is the public demo | 1.765, 0 of 30 readable | B |
| Continued to 4,000 steps | 1.671, 0 of 30 readable | B |
| TinyStories and SimpleStories mixture, 70,000 to 720,000 steps | 1.305 falling to 1.195, between 1 and 5 of 30 readable | C |
| Supervised training on the 320,000-step model | 1.171, 3 of 30 readable. Missed its gate | C, final stories |
| Tighter sampling (temperature 0.8, top-k 20) | 5 of 30 readable against 1 of 30. Rejected because severe repetitions rose from 2 to 3 | same weights |
| Punctuation repair | 1 of 30 against 2 of 30. No help | C |
| Whole stories, 200 million bytes, 1,536-byte context | 1.153, **0 of 60 readable** | D |

Full records: [Run 1](version-1/run-01-evaluation.md), [longer training](version-1/model-improvement.md), [open-data experiment](version-1/open-data-experiment.md) and [whole stories](prompt-to-story.md). The [research report](research/story-quality-research.md) analyses the failure.

## What the last model got wrong

These compare its 60 stories with the real endings of the same openings.

| Measure | Version 1 | Real stories |
|---|---:|---:|
| Words that are not in the training vocabulary | 2.54% | 0.13% |
| Stories with at least one such word | 56 of 60 | 7 of 60 |
| Opening character still present in the last third | 10 of 24 | 19 of 24 |

It invented words such as "plicked" and "speakfast", broke grammar in the first sentence, and changed characters halfway. The errors did not grow with position, so story length was not the cause.

## Mistakes, and what each one taught us

**1. We changed the data and the training length, but never the model.** Every GPT run used width 128, 4 layers, dropout 0.2 and the same constant learning rate. Published models of this shape also write weak stories: 51 of 100 for coherence, against 75 at width 256 with 6 layers and about 86 at 30 million parameters. *Lesson: test the biggest assumptions first. Check what others reached with the same design before spending compute on it.*

**2. We kept byte input without testing it.** Each word was several separate chances to make a mistake, and each story was about four times longer than it needed to be. *Lesson: the tokenizer is part of the model. Choose it on evidence.*

**3. We protected the original classes for too long.** Keeping the lecture code unchanged was a good constraint for learning from it, and a bad one for story quality. It ruled out simple improvements such as a faster attention function. *Lesson: separate "preserve the original" from "build the product". Version 2 uses new code, and the lecture files stay as they were.*

**4. We trained with a recipe from a lecture demo.** The learning rate never decayed, each update saw only four stories, and dropout came from a different setting. We never measured training loss with dropout off, so we could not tell underfitting from anything else. *Lesson: use a standard recipe with warmup and decay, and log the numbers that explain a failure.*

**5. We treated noise as progress.** The mixture checkpoints scored 1 to 5 of 30 readable. Statistically they were the same: if all were equally good, one of them would still reach 5 of 30 about 79% of the time. We still chose a parent model on one of those counts. *Lesson: use larger tests, confidence intervals and finer measures than pass or fail.*

**6. We added length before quality.** The whole-story run extended a weak model to a longer context, and most of the new position table started from random values. *Lesson: get readable sentences first.*

**7. The training requests did not match the test requests.** None of the 20,000 training pairs stated a word count. All 60 test requests did. The dataset's own "words to use" lists were wrong in about 27% of entries. *Lesson: derive every requirement from the finished story, so it is always true.*

**8. We wasted free GPU time.** Kaggle gave us two T4s and we used one. We also ran in 32-bit precision with about 1 GB of a 16 GB card in use. *Lesson: measure the hardware use in the first smoke test.*

**9. A slow duplicate check cost a full job.** The first corpus build timed out after 90 minutes. Phrases such as "once upon a time, there" appear in about 42% of TinyStories, and the check compared thousands of stories for each new one. Checking rare phrases first made it about 960 times faster with identical decisions. *Lesson: profile on real data before a long job, and print progress.*

## What worked, and is kept

- Pinned data revisions and SHA-256 checks on every file.
- Duplicate and leakage checks between training and test stories.
- Blind review, with scores frozen before the answer key is opened. This is what stopped us from releasing weak models.
- Sealed final requests that nobody has looked at.
- Checkpoints that resume exactly, tested by interrupting them.
- The free Kaggle workflow, with the GPU guard that stops training on a laptop.

## Where things are

- Code: `nanogpt/` and `notebooks/`. The original lecture files are at the repository root and are still checked by hash.
- Public demo: the step-3,000 model, in `weights/best.pt`. It stays until version 2 earns its place.
- The last version 1 state on GitHub is commit `cee5f90`.
- The last version 1 plan is [in the archive](version-1/archive/version-1-plan.md).
