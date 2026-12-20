# Replace the tiny byte model before tuning it

Our story model is too small, and it has to learn English one byte at a time. Those are the two best-supported reasons its stories are unreadable. The recommended fix is a new model trained from scratch: width 256, 6 layers, a 4,096-entry subword vocabulary, a 512-token context, no dropout, and a learning rate that rises briefly and then falls. It needs no change to the lecture classes. The full plan should take about 4 to 9 hours of free T4 time (estimate), and the first checks need no training. We are highly confident that the current model cannot pass the release gate. We have medium to high confidence that the new one will write much better. We have low confidence that it will reach 96 of 120, so the plan adds a nearer milestone of 30 of 60. You need to approve the vocabulary change before the main run can be built.

*Prepared 20 December 2026. "Estimate" marks a calculation or judgement, not a measurement.*

## What our own runs prove, and what they do not

**The latest model produced 0 readable stories out of 60**, after 200 million bytes of story training (`docs/prompt-to-story.md`). Its stories have about the right length and reach the end marker. The sentences themselves are broken. About 2.5% of its words are not in the training vocabulary, against 0.13% in real stories. That is about 20 times the normal rate, and 56 of 60 stories contain at least one such word. The rate stays flat from start to finish, so the model is not failing because stories are long.

**More of the same training will not fix it.** We score models in *bits per byte*: the average number of bits needed to predict each next byte of text, where lower is better. Doubling story training from 100 to 200 million bytes moved the score only from 1.191 to 1.153. Readable stories stayed at zero. In the earlier mixture run, ten times more training also brought no readability trend.

**The small differences we have been chasing are mostly noise.** The earlier checkpoints scored between 1 and 5 readable out of 30. If they were all equally good, some checkpoint would still reach 5 or more 79% of the time. The choice of the 320,000-step parent rested on one of those counts.

Three things remain unproven. First, we have no evidence about following requests, because every story test so far completed a real opening. Second, we cannot say which setting is at fault. Every GPT run used the same width, depth, dropout and constant learning rate. Third, the model looks underfitted, meaning it has not fully learned even its training text. We never measured training loss with dropout switched off, so this is not confirmed. The full audit is in `artifacts/research_notes/NanoGPT story quality fixes/internal_evidence.md`.

## Size and byte input are the best-supported causes

This ranking reflects strength of evidence, not proven effect on our model. The published models that match our shapes use GPT-Neo or Llama-style blocks, not the lecture classes. **They are guides, not proof.**

| Rank | Cause | Key number | Strength for our case |
|---:|---|---|---|
| 1 | Model too small | Coherence 51.4 of 100 at our shape, 75.0 at 256 × 6 ([SimpleStories](https://huggingface.co/SimpleStories/SimpleStories-1.25M)) | Strong: same shapes, same kind of text |
| 2 | Byte-level input | Byte models 15% to 29% worse at equal compute ([SpaceByte](https://arxiv.org/html/2404.14408v2)) | Medium: controlled, but much larger models |
| 3 | Constant learning rate and tiny batch | Best loss 2.711 constant, 2.571 with decay ([Straight to Zero](https://arxiv.org/pdf/2502.15938)) | Medium: controlled, but a 610M model |
| 4 | Dropout 0.2 | Masked-token accuracy fell from 64.5 to 63.6 in one-pass training ([To Repeat or Not](https://arxiv.org/pdf/2305.13230)) | Weak to medium: **unproven for us** |
| 5 | Sampling from every byte | 1 of 30 readable became 5 of 30 (`docs/open-data-experiment.md`) | Weak: p = 0.19, on an older model |
| 6 | Training pairs do not match requests | 0 of 20,000 pairs state a word count; 60 of 60 development requests do | Measured, but **not a cause of today's failure** |

**Size.** The TinyStories paper agrees with SimpleStories. At our shape, 128 wide and 4 layers, GPT-4 gave 6.6 for consistency and 5.5 for plot, out of 10. At 256 × 4 the scores were 7.8 and 7.2 ([TinyStories, Figure 4](https://arxiv.org/pdf/2305.07759)). Both sets of models used subword vocabularies, so a byte model of the same shape has a harder job. SimpleStories gains only 2 more coherence points going from 5M to 11M parameters. That makes 256 × 6 a sensible stopping point for now.

**Byte input.** A *tokenizer* splits text into the units a model reads. Ours uses single bytes, so every word is several separate chances to go wrong. A 4,096-entry subword tokenizer stores most common words as one unit. Our stories would shrink from about 871 bytes to 214 tokens. Misspellings should drop sharply, though the model could still join word pieces badly. One caution: an 85M-parameter study found characters and subwords nearly equal on grammar tests ([From Babble to Words](https://arxiv.org/html/2410.22906)). No published test compares the two at our size on stories.

**Learning rate and batch.** *Learning-rate decay* means shrinking the update size towards zero as training ends, so the model settles instead of jittering. We never did this. We also update on about 3,400 bytes at a time, while the small [stories260K](https://huggingface.co/karpathy/tinyllamas/blob/main/stories260K/readme.md) recipe uses 65,536 tokens. Small batches can work well when the other settings are tuned to match ([small-batch study](https://arxiv.org/pdf/2507.07101)). The likely problem is the combination of a small batch and no decay.

**Dropout.** *Dropout* randomly switches off part of the network during training to prevent memorizing. It hurt small underfitted image models: one fell from 73.9% to 67.9% accuracy ([Dropout Reduces Underfitting](https://arxiv.org/pdf/2303.01500)). The released [TinyStories](https://huggingface.co/roneneldan/TinyStories-8M/blob/main/config.json) and [SimpleStories](https://huggingface.co/SimpleStories/SimpleStories-5M/blob/main/config.json) models set it to 0. Our 0.2 came from the lecture's larger model on a tiny text. This makes 0 the better default, but nobody has tested it on a story model our size.

**How far behind are we?** On TinyStories alone, our model probably scores about 0.95 to 1.05 bits per byte (estimate; we never logged it by source). Published subword models with about 1M parameters convert to roughly 0.66 to 0.77. Those with 5M convert to 0.62 to 0.66 ([training sweep](https://arxiv.org/html/2609.27581), converted estimates based on training loss). The model is therefore behind even for its own size.

## Spend under an hour on checks before training anything

Kaggle's dual-T4 machine costs the same quota as one GPU, and our last run left the second GPU idle. **Running two versions side by side doubles the experiments at no extra quota.** The thresholds below are my proposals. Freeze them before each step.

| Step | T4 hours (estimate) | Pass or stop rule | What it decides | Code change |
|---|---:|---|---|---|
| **1a.** Score the 200M model per source, with dropout off, on 1,000 fixed training stories and the validation set | Under 0.1 | Training within 0.02 bits per byte of validation: underfitting confirmed. Training better by over 0.05: overfitting, so keep some dropout and add stories | Whether a bigger, less restricted model is the right direction | Small evaluation script |
| **1b.** Rerun the same 60 openings with temperature 0.7, 0.8 and 1.0 at top-p 0.9, plus top-k 40 | 0.3 | Useful if unknown words fall below 1.3% with at most 6 severe repetitions | How much of the damage is sampling | Yes: `nanogpt/story_generation.py` rejects other samplers |
| **1c.** Run the public TinyStories-Instruct 8M, 28M and 33M models on the 60 development requests, and mix in real stories | 0.2 | See the gate section | Whether our gate is reachable at all | Small script to reformat requests |
| **2.** Continue the 200M model for 50M bytes with decay, dropout 0 and 0.2 side by side | 0.3 | Decay helps if loss falls at least 0.03. Dropout matters if the arms differ by at least 0.02 | Tests the new trainer. If 0.2 wins, add a 0.1 arm to step 3 | Yes: schedule, clipping, dropout setting |
| **3.** Build the subword path, profile 200 updates, then run one-pass pilots (51M tokens) at peak rates 1e-3 and 3e-3, then 2e-3 and a 2,048 vocabulary | 0.9 to 1.5 | Continue if the best pilot is at or below 0.80 on TinyStories. Otherwise stop and debug | Learning rate and vocabulary | Yes: the largest change |
| **4.** Main run from scratch, four passes, in two arms: plain stories, and stories with a request in front of 50% to 75% of them | 1.2 to 3.1 | Pass: at or below 0.70 on TinyStories, unknown words at most 0.5%, 95% ending properly, 30 of 60 readable. At 15 to 29 readable, do one eight-pass run. Below 15, stop | Whether this shape can write, and whether requests belong in pretraining | Yes: request-building script |
| **5.** Supervised training on 100,000 to 200,000 new request pairs, 2 to 4 passes | 0.3 to 2.4 | Single attempts: length right 95%, required words 80%, all automatic checks 70% | Whether it follows requests | Mostly data preparation |
| **6.** Blind review on the 60 development requests | 0.5 | At least 30 of 60 full passes | Whether to continue to the sealed set | Retry logic, if you allow it |

Only the step 2 time rests on a measured training speed. The other training times come from a rough cost model and one outside T4 measurement. Kaggle's quota is 30 hours a week, so the plan fits even with repeats.

**Step 2 will not make the current model readable.** Decay should buy only about 0.03 to 0.09 bits per byte (estimate). Its value is proving the new trainer code on known weights. A result there does not settle dropout for the new model.

**Code work.** The new vocabulary needs edits outside the lecture files. `nanogpt/model.py` fixes the vocabulary at 256, and batching, the end marker, generation and the demo all assume bytes. The trainer also accepts only listed profiles. The five lecture files stay unchanged.

**New request pairs.** Each requirement should be read from the finished story, so it is always true. Include the word count, exact phrases, paragraph count and character name, in many different wordings. Do not copy the original TinyStories-Instruct word lists: only 73.6% of sampled entries contain every listed word in its exact form (our count from the [public files](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct/tree/main)). Apply the 36 private exclusions here too.

**Where the research notes disagreed,** I chose as follows:

| Question | Options in the notes | Choice and reason |
|---|---|---|
| Peak learning rate | 1e-4 (SimpleStories) up to about 4e-3 (sweep formula) | Pilot 1e-3 to 3e-3. The sweep's model design differs from the lecture's, so its best rate may run too hot |
| Batch size | About 5,400 tokens, or 64 stories | 64 stories, about 14,000 tokens. The 5,400 figure assumes one pass, and we plan four |
| Vocabulary | 2,048 or 4,096 | 4,096. It matches the published 5M model and leaves more room for the request |
| Byte model at 256 × 6 | Run as a comparison, or skip | Skip unless you want to keep bytes. It needs about 7 to 9 hours (estimate). The cost is that we will not know how much the vocabulary alone helped |
| Second GPU in the main run | Dropout 0.1, or requests in pretraining | Requests. Evidence from larger models favors them ([Instruction Pre-Training](https://arxiv.org/abs/2406.14491)), and it is closer to the product goal |

## Reaching 96 of 120 is unlikely with this model

**To pass reliably, the true success rate must be about 84%, not 80%.** The gate needs 96 of 120 overall and 17 of 24 in each of five groups. A score of 96 of 120 is itself consistent with a true rate anywhere from 72.0% to 86.2%.

| True pass rate | Chance of passing both count rules |
|---:|---:|
| 70% | 0.7% |
| 80% | 46% |
| 83.7% | 80% |
| 85.5% | 90% |

My estimate for a well-trained model of 5M to 10M parameters is 15% to 45% on a single attempt. With *best-of-N*, the system writes up to N stories and shows the first one that passes automatic checks. That could lift the rate to about 30% to 60% with eight tries. **The chance of meeting the full gate is then under 5% for single attempts and about 10% with retries.** These figures are judgement, not measurement. Retries cannot repair a weak plot, because code cannot see one.

Published scores near 8 of 10 should not be read as an 80% pass rate. In the TinyStories paper's own example, the 8.3M model scored 8 for consistency while missing a required word ([Figure 12](https://arxiv.org/pdf/2305.07759)).

Step 1c tests this cheaply. Score the public models on adherence and plot only, because their request format has no length or paragraph field. If the 33M model passes at least 48 of 60, the standard is reachable by a small model, though perhaps not by ours. At 30 to 47, treat 96 of 120 as a long-term target. Below 30, narrow the promise or revisit the gate. Real stories with true requests should pass at least 90% of the time. If they do not, the reviewers or rules are too strict.

**The intermediate milestone is 30 of 60 full passes on development requests.** A system with a true rate of 40% would reach that only 7.5% of the time. One at 55% would reach it 82% of the time. Open the sealed set only after at least 52 of 60 on fresh requests, which predicts about an 83% chance on the count rules. Pass/fail alone is too coarse for development. It showed 0 of 180 while unknown words fell from 18% to 2.5%. Report unknown words, each requirement and the 0 to 2 scores as well.

## Four decisions need you

| Decision | Recommendation | What it changes |
|---|---|---|
| **Allow a subword tokenizer?** | Yes | `AGENTS.md` assumes next-byte probabilities; the diagnostic becomes next-token. The lecture classes do not change. Old checkpoints cannot be reused |
| **Move to width 256 with 6 layers?** | Yes | About 7.0M parameters instead of 1.05M. The project plan allowed a larger profile if the small one missed its story benchmark, and it did |
| **May the product retry (best-of-N)?** | Yes, with N fixed in advance | Report the single-attempt rate beside the system rate, plus average tries. Requests where all tries fail count as failures. Never call the system rate the model's rate |
| **Keep the gate at 96 of 120?** | Keep it for now, with 30 of 60 as the next milestone | Revisit after step 1c. Any change must come before the sealed set is opened |

If you decline the tokenizer, the fallback is the 5.26M byte model. It is possible, but slower and less well supported.

## What we still do not know

No published model has been tested against our exact gate, so no source can tell us our pass rate. The published quality scores come mostly from AI judges. In one study, every AI judge rated stories higher than people did ([AACL 2026](https://aclanthology.org/2026.aacl-long.203/)). Our own 0 of 60 came from one automated reviewer. A person should check at least 30 stories in each deciding review.

We have never repeated a run with a second random seed, so small differences between arms prove little. The new model changes size, vocabulary, schedule and dropout together. If it works, we will know the recipe works, not which part mattered most. The loss targets come from converted figures, and good loss does not guarantee readable stories. The speed of the new model on a T4 is unmeasured until step 3. This corpus also cannot support the later 300 to 600 word goal, because its longest story is 332 words.

## Conclusion

The main lesson is about the order of work. We spent most of our compute extending one small design, while the basic choices of size, vocabulary and schedule were never tested. The next hour of free quota is better spent on a different model than on a longer run.

The first move is small. Approve or decline the tokenizer, and run steps 1a to 1c. For well under an hour of T4 time, they should show whether the model is underfitting, how much sampling costs us, and whether the gate is realistic for small models.
