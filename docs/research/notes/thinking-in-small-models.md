# Can "thinking" help small models write short request-following stories? Research notes

Collected 22 December 2026. Every figure below was read from the linked primary source (arXiv abstract, arXiv HTML or ar5iv render, official model card, or the named blog). Lines marked **[inference]** are my own reasoning, not a source claim. Lines marked **[unverified]** are things I could not confirm.

---

## 1. Chain-of-thought distillation into small students

### Distilling step-by-step (Hsieh et al. 2023), https://arxiv.org/abs/2305.02301 (details: https://ar5iv.labs.arxiv.org/html/2305.02301)
- Students: T5-Base 220M, T5-Large 770M, T5-XXL 11B. Teacher: PaLM 540B. Datasets: e-SNLI, ANLI, CQA, SVAMP.
- Multi-task framing: the student learns `[label]` and `[rationale]` as two tasks, loss = L_label + λ·L_rationale. **Rationales are used only in training; at test time the model outputs the label without generating a rationale.** So there is no extra inference cost.
- 770M T5 beats few-shot PaLM 540B on ANLI using 80% of the data; standard finetuning cannot match it with 100%.
- 220M T5 beats PaLM few-shot CoT on e-SNLI (>2000x smaller). On e-SNLI, 12.5% of labelled data beats standard finetuning on 100%.
- **Relevance [inference]:** the "rationale as auxiliary training target" trick is the cheapest form of distilled thinking. A story model could be trained to emit a plan in one task and a story in another, then run with or without the plan.

### Teaching Small Language Models to Reason (Magister et al. 2022), https://arxiv.org/abs/2212.08410 (details: https://ar5iv.labs.arxiv.org/html/2212.08410)
- Teachers PaLM 540B and GPT-3 175B. Students T5 small, base (220M), XL (3B), XXL (11B).
- T5 XXL GSM8K: 8.11% → 21.99% (PaLM CoT), 38.21% with a calculator. GPT-3 CoT: 18.42%.
- StrategyQA with GPT-3 CoT fell below baseline (63.77% vs 68.12%), so CoT distillation can hurt.
- T5 base "with 44 times fewer parameters than T5 XXL, matches the performance of the baseline T5 XXL when trained on CoT data." Exact small-model numbers are only in a figure.
- Data size mattered: 4% of GSM8K data (213 examples) gave 6.29%; 100% (5,337) gave 21.99%.

### Specializing Smaller Language Models towards Multi-Step Reasoning (Fu et al. 2023), https://arxiv.org/abs/2301.12726 (details: https://ar5iv.labs.arxiv.org/html/2301.12726)
- Teacher GPT-3.5; students FlanT5 250M / 760M / 3B / 11B.
- GSM8K test, before → after: 250M 3.0 → 13.4; 760M 6.9 → 20.2; 3B 13.5 → 22.4; 11B 16.1 → 27.1.
- Cost: generic ability collapsed. BigBench-Hard CoT, before → after: 250M 25.9 → 0.1; 760M 30.9 → 0.3; 11B 41.8 → 0.0. The paper says specialised models "lose all the CoT prompting abilities on BBH".
- **Relevance [inference]:** at small sizes, capacity is a budget. Specialising on one narrow skill (our story format) is the right trade, and what we lose is general ability we do not need.
- [unverified] The ar5iv table layout was garbled; values were matched to columns using the paper's text.

### Symbolic Chain-of-Thought Distillation, SCoTD (Li et al. 2023), https://arxiv.org/abs/2306.14050 (details: https://ar5iv.labs.arxiv.org/html/2306.14050)
- Teacher GPT-3 code-davinci-002 (175B). Students OPT 125M to 1.3B, with OPT-1.3B as the main student.
- **N = 30 sampled rationales per training example.** "Sampling many reasoning chains per instance from the teacher is paramount." N = 50 was similar to N = 30.
- OPT-1.3B, fully supervised, label-only → SCoTD: CSQA 63.0 → 67.0; QuaRel 59.0 → 83.8; OpenBookQA 60.2 → 67.0. Greedy single CoT was worse than SCoTD on QuaRel (71.2) and OpenBookQA (50.0, below label-only).
- Humans judged student rationales "comparable to the teacher".
- Exact 125M and 350M numbers are only in a figure.
- **Relevance [inference]:** this is the strongest evidence that distilled reasoning can help at 125M–1.3B. The key is many diverse teacher samples per prompt, not one greedy trace.

### Small Models Struggle to Learn from Strong Reasoners (Li et al. 2025), https://arxiv.org/abs/2502.12143 (details: https://arxiv.org/html/2502.12143)
- Core claim: "small models (≤3B parameters) do not consistently benefit from long chain-of-thought (CoT) reasoning or distillation from larger models."
- Long-CoT teacher QwQ-32B-Preview; short-CoT teacher Qwen2.5-32B-Instruct. Training set: 7.5k MATH prompts.
- Average over 5 math benchmarks, long CoT vs short CoT: Qwen2.5-0.5B 14.8 vs 19.5; 1.5B 27.0 vs 34.2; 3B 40.3 vs 43.4; 7B 48.9 vs 47.2; 14B 59.2 vs 54.3; 32B 73.0 vs 59.3. Llama-3.2-1B 15.8 vs 19.5; Llama-3.2-3B 32.5 vs 33.1; Llama-3.1-8B 35.2 vs 31.5. **Long CoT starts paying off at about 7–8B.**
- Large vs small teacher: Qwen2.5-0.5B did better with the small teacher (−3.5), 1.5B (−0.8), 3B roughly even (+0.3), 7B better with the large teacher (+6.6).
- **Mix Distillation fix:** mix long and short CoT (or large- and small-teacher CoT) at weight α = 0.2, about a 1:4 ratio. Qwen2.5-3B average: long CoT 40.3; short CoT 43.4; Mix-Long 45.9; Mix-Large 45.8. MATH: long 56.2, short 61.0, Mix-Long 64.7.
- Reported average response lengths: long CoT about 3,385 tokens, short CoT about 576. [unverified] It is unclear whether these are teacher-data or student-output lengths.
- Caveats: math only. AIME has 30 problems, so each is worth 3.3 points.

### s1: Simple test-time scaling (Muennighoff et al. 2025), https://arxiv.org/abs/2501.19393 (details: https://arxiv.org/html/2501.19393)
- s1K: 1,000 questions chosen from 59,029 by quality, difficulty and diversity. Base model Qwen2.5-32B-Instruct. About 26 minutes on 16 H100s (7 H100 GPU-hours, versus 394 for the 59K version).
- **Budget forcing:** stop thinking early by inserting the end-of-thinking delimiter, or extend it by suppressing that delimiter and appending "Wait".
- AIME24: 50.0% without extrapolation; the abstract cites up to 57% with more test-time budget.
- Training on all 59K gave little extra: AIME24 53.3 vs 50.0.
- Selection ablations on AIME24: random 36.7, diversity-only 26.7, longest-only 33.3, s1K 50.0. Data choice matters.
- The full 59K pool averages 3.6K thinking tokens. s1 does not fine-tune small models.

### LIMA (Zhou et al. 2023), https://arxiv.org/abs/2305.11206
- LLaMA 65B plus 1,000 curated examples. Responses were equal to or better than GPT-4 in 43% of cases, Bard 58%, DaVinci003 65%.
- "almost all knowledge in large language models is learned during pretraining, and only limited instruction tuning data is necessary."

### LIMO (Ye et al. 2025), https://arxiv.org/abs/2502.03387 (details: https://arxiv.org/html/2502.03387)
- 800 samples in the current HTML version ([unverified] earlier versions may say 817). Base Qwen2.5-32B-Instruct. AIME24 63.3%, MATH500 95.6%.
- **Backbone size and pretraining dominate.** Same 800 samples, AIME24: Qwen2.5-3B 2.5; 32B 63.3; 72B 68.3. Qwen1.5-32B-Chat scored 9.2 against Qwen2.5-32B's 63.3.
- Hypothesis text: the threshold depends on "the completeness of the model's pre-trained knowledge base".
- **Relevance [inference]:** tiny high-quality sets only *elicit* skills already present from pretraining. They do not create them in a 3B or smaller model.

### Answer to Q1
- **Smallest size where distilled reasoning helps:** 125M–1.3B (SCoTD with OPT) and 220M–250M (Distilling step-by-step; Fu et al. FlanT5-250M GSM8K 3.0 → 13.4). These are short rationales on narrow tasks.
- **Long or short traces for small students:** short wins at ≤3B, by 0.6–7.1 points in 2502.12143. Long traces help only from about 7–8B. A 1:4 long:short mix beat both at 3B.
- None of these studies tested story writing. All are QA or math.

---

## 2. Qwen3 built-in thinking at 0.6B / 1.7B / 4B (Qwen3 Technical Report, https://arxiv.org/abs/2505.09388, tables from https://arxiv.org/html/2505.09388)

### How small models got thinking: strong-to-weak distillation
- Flagship models (235B-A22B, 32B) used four stages: long-CoT cold start, reasoning RL (GRPO on 3,995 query-verifier pairs), Thinking Mode Fusion, and general RL.
- 0.6B, 1.7B, 4B, 8B, 14B and 30B-A3B were trained by **strong-to-weak distillation** instead:
  1. Off-policy: SFT on teacher outputs in both /think and /no_think modes.
  2. On-policy: the student samples, and its logits are aligned to the teacher (Qwen3-32B or Qwen3-235B-A22B) by minimising KL.
- Claimed cost: "1/10 of the GPU hours" of the four-stage method.
- Qwen3-8B, Table 21, AIME'24 / AIME'25 (pass@64 in brackets):
  - off-policy distillation: 55.0 (90.0) / 42.8 (83.3)
  - + RL: 67.6 (90.0) / 55.5 (83.3), at 17,920 GPU-hours
  - + on-policy distillation: 74.4 (93.3) / 65.5 (86.7), at 1,800 GPU-hours
- Thinking budget: when the budget is reached, a stop-thinking instruction and `</think>` are inserted. The paper says this ability emerged from Thinking Mode Fusion without being trained explicitly. `/think` is the default and `/no_think` switches thinking off.
- All Qwen3 models share one tokenizer: byte-level BPE with **151,669** entries. 0.6B and 1.7B have 28 layers and 16/8 heads; 4B has 36 layers and 32/8 heads. All tie input and output embeddings. Pretraining used 36T tokens in 119 languages.

### Thinking vs non-thinking scores (Tables 17–20; quoted raw rows checked)
| Benchmark | 0.6B think | 0.6B no-think | 1.7B think | 1.7B no-think | 4B think | 4B no-think |
|---|---|---|---|---|---|---|
| Creative Writing v3 | 30.6 | 28.4 | 48.0 | 43.6 | 61.1 | 53.6 |
| WritingBench | 5.61 | 5.13 | 7.02 | 6.54 | 7.35 | 6.85 |
| IFEval strict prompt | 59.2 | 54.5 | 72.5 | 68.2 | 81.9 | 81.2 |
| Arena-Hard | 8.5 | 6.5 | 43.1 | 36.9 | 76.6 | 66.2 |
| Multi-IF | 36.1 | 33.3 | 51.2 | 44.7 | 66.3 | 61.3 |

- Thinking gains on Creative Writing v3: +2.2 at 0.6B, +4.4 at 1.7B, +7.5 at 4B. **The gain grows with size.**
- Comparators in the same tables:
  - Gemma-3-1B-IT, non-thinking: Creative Writing v3 **52.8**, which beats Qwen3-1.7B *with* thinking (48.0).
  - Qwen2.5-3B-Instruct: 42.8.
  - DeepSeek-R1-Distill-Qwen-1.5B, thinking: **16.4**, a math-distilled reasoner that is bad at writing.
  - Gemma-3-12B-IT, non-thinking: 79.9, above Qwen3-8B thinking (75.0).
- **[inference]** Writing-specific training data matters more than thinking. Thinking gives only a few points on writing at ≤1.7B.
- Evaluation max output: 32,768 tokens; AIME uses 38,912. RULER used a thinking budget of 8,192.
- **Typical thinking length in tokens: not reported** in the report or model card [unverified]. We must measure it on our own prompts.
- Model card (https://huggingface.co/Qwen/Qwen3-0.6B): thinking mode T=0.6, TopP=0.95, TopK=20. Non-thinking T=0.7, TopP=0.8. "DO NOT use greedy decoding" in thinking mode because it causes endless repetition. presence_penalty 0–2 is suggested against repetition. Licence Apache-2.0.
- [unverified] Creative Writing v3 and WritingBench are LLM-judged. I did not check their judge models or scales.

---

## 3. On-policy distillation

### GKD (Agarwal et al., ICLR 2024), https://arxiv.org/abs/2306.13649 (details: https://ar5iv.labs.arxiv.org/html/2306.13649)
- The student trains on its own samples, with the teacher's token distribution as the target. The divergence can be forward KL, reverse KL or JSD.
- Teacher: T5-XL (~3B). Students: T5-small 77M, base 250M, large 800M.
- "relative gains of 2.1× on summarization, 1.7× on machine translation, and 1.9× on arithmetic reasoning" over baseline KD.
- XSum ROUGE-2: teacher 22. Distilled students 13.4 (small), 17.9 (base), 19.6 (large).
- On-policy GKD with only 5% of the data beat supervised KD on 100%.
- The best divergence is task-dependent. Mode-seeking divergences (reverse KL, JSD 0.9) were best for summarisation with temperature sampling. Reverse KL was best for instruction tuning.
- On GSM8K, at least 25% of the data must be on-policy.

### MiniLLM (Gu et al., ICLR 2024), https://arxiv.org/abs/2306.08543 (details: https://ar5iv.labs.arxiv.org/html/2306.08543)
- Reverse KL with on-policy optimisation. Tested from 120M to 13B.
- GPT-2 120M student, GPT-2 1.5B teacher, DollyEval GPT-4 score: SFT 38.6; word-level KD 40.3; SeqKD 41.2; MiniLLM 44.7 (teacher 58.4). S-NI ROUGE-L: SFT 16.3, MiniLLM 25.3 (teacher 27.6).
- No total compute is reported for 120M. Phase 2 runs 5,000 steps with 256 samples per batch, and the teacher is also queried during sampling (α = 0.2).

### Thinking Machines, "On-Policy Distillation" (2025), https://thinkingmachines.ai/blog/on-policy-distillation/
- Loss: per-token reverse KL KL(π_student ‖ π_teacher) on the student's own samples, with discount 0. Teacher log-probs give a dense per-token reward.
- Qwen3-8B-Base student, reasoning: SFT-400K gives 60% AIME'24. On-policy distillation reaches 70% "in about 150 steps" (~77K prompts, 4 samples per prompt). RL gives 68%. Extrapolated SFT-2M gives ~70%.
- Cost: 9x cheaper in FLOPs than extending SFT when SFT data is amortised (~18x in GPU-hours). About 30x when the teacher's sampling cost is counted. Self-distillation is about 50–100x cheaper than RL (7–10x fewer steps).
- Continual learning: mid-training on documents dropped IF-eval from 85% to 45% (100% documents) or 79% (70/30 mix). On-policy distillation brought it back to 83% with no knowledge loss. SFT on the model's own samples degraded IF-eval.
- **Tokenizer:** the blog does not state the requirement explicitly. **[inference]** Per-token reverse KL needs the teacher's log-prob for each student token, which in practice means a shared tokenizer (all Qwen3 models share one).

### Cross-tokenizer methods
- **ULD** (Boizard et al. 2024), https://arxiv.org/abs/2402.12030 (details: https://arxiv.org/html/2402.12030v3): an optimal-transport loss over sorted probability vectors. Teachers Llama-2-7B-Chat and Mistral-7B-Instruct; students OPT-350m, Pythia-410m, Bloomz-560m. Against SFT on teacher text, averaged over teachers and students: SQuAD F1 72.03 → 74.33; QED 49.34 → 51.77; FairytaleQA BERTScore 32.94 → 33.65; PubMedQA 28.67 → 30.06; DialogSum 26.09 → 27.14. That is about **+1.6 points on average**, a small gain.
- **DSKD** (Zhang et al. 2024), https://arxiv.org/abs/2406.17328 (details: https://arxiv.org/html/2406.17328): cross-model attention aligns the two vocabularies. Average ROUGE-L:
  - GPT2-120M student, Qwen1.5-1.8B teacher: SFT 16.62; ULD 17.11; MinED 17.46; DSKD-CMA 18.02.
  - TinyLLaMA-1.1B student, Mistral-7B teacher: SFT 21.68; ULD 20.64 (below SFT); DSKD 26.99.
- **GOLD** (Hugging Face, Oct 2025), https://huggingfaceh4-on-policy-distillation.hf.space/: ULD made on-policy, with token merging and a vocabulary mapping. On Countdown with a Llama-3.2-1B student and Qwen3-4B teacher, GOLD recovered 60% of teacher performance against ULD's 10%. Same-tokenizer GKD "outperforms GRPO by 2x"; cross-tokenizer GOLD beats GRPO by 20%. **Quality falls as tokenizer similarity drops:** the Gemma-3-1B student, whose tokenizer similarity is 0.063, only reached 0.0305. Training needed about 1,000 steps before clear improvement. It is implemented as TRL `GOLDTrainer` with `use_uld_loss`.
- Answer to Q3:
  - Cost: on-policy distillation is about 1/10 of RL's GPU-hours (Qwen3) and 9–30x cheaper than more SFT (Thinking Machines).
  - Tokenizer: standard on-policy distillation effectively needs a shared tokenizer. Cross-tokenizer variants work but are weaker and degrade when tokenizers differ a lot.
  - **[inference]** For a from-scratch ~30M model with a custom tokenizer, adopting Qwen3's 151,669-entry vocabulary would cost about 77M embedding parameters at d=512, which is bigger than the model. The practical options are (a) sequence-level distillation, which is SFT on teacher text and is what we already do, or (b) a small teacher sharing our tokenizer.

---

## 4. Planning as thinking for stories

- **Plan-and-write** (Yao et al., AAAI 2019), https://arxiv.org/abs/1811.05701 (details: https://ar5iv.labs.arxiv.org/html/1811.05701):
  - The title produces a storyline of one RAKE keyword per sentence, then a 5-sentence ROCStories story. Models are small LSTM/GRU seq2seq with 500-dim embeddings; total parameters are not reported.
  - Static plan vs no-plan Cond-LM, human preference %: fidelity to title **38.5 vs 16.3**; coherence 39.4 vs 32.3; interest 39.5 vs 35.7; overall 40.9 vs 34.2.
  - Planning also reduced inter-story repetition. Static (plan everything first) beat dynamic interleaving.
- **Hierarchical Neural Story Generation** (Fan et al. 2018), https://arxiv.org/abs/1805.04833 (details: https://ar5iv.labs.arxiv.org/html/1805.04833): WritingPrompts has 303,358 stories. Prompt-then-story hierarchical generation was preferred 67.32% vs 32.68% over a language model. The fusion model raised human prompt-story pairing accuracy by 7%.
- **Strategies for Structuring Story Generation** (Fan et al. 2019), https://arxiv.org/abs/1902.01109 (details: https://ar5iv.labs.arxiv.org/html/1902.01109):
  - Pipeline: an SRL predicate-argument plan, then a story with entity placeholders, then the entity names filled in.
  - Preferred over the Fusion baseline "by about 60%".
  - Unique verbs per story: Fusion 10.3, SRL plan 14.4, plan + verb attention 15.9 (human 34.0). Unique entities: 0.47 → 2.16.
- **Re3** (Yang et al., EMNLP 2022), https://arxiv.org/abs/2210.06774 (details: https://ar5iv.labs.arxiv.org/html/2210.06774):
  - Pipeline: plan (setting, characters, 3-point outline), draft, rerank, edit. Stories are 2,000–2,500 words.
  - Against a rolling baseline: coherent plot 60.0% vs 45.7% (+14 absolute); premise relevance 64.0% vs 44.0% (+20).
  - **The rerankers are small Longformer-Base classifiers** for coherence and relevance.
- **DOC** (Yang et al., ACL 2023), https://arxiv.org/abs/2212.10077 (details: https://ar5iv.labs.arxiv.org/html/2212.10077): a detailed hierarchical outline plus a FUDGE controller with an OPT-350m discriminator. Against Re3: plot coherence 67.6 vs 45.1 (+22.5); outline relevance 65.3 vs 37.1 (+28.2); interestingness 60.1 vs 39.4 (+20.7).
- **TinyStories** (Eldan and Li 2023), https://arxiv.org/abs/2305.07759 (details: https://ar5iv.labs.arxiv.org/html/2305.07759):
  - Vocabulary of about 1,500 words. Each story gets 3 required words (verb, noun, adjective) and a random set of features (dialogue, plot twist, bad ending, moral value).
  - **TinyStories-Instruct** prefixes each story with instructions: a word list, a required sentence, features, and a 1–2 line summary. The summary acts as a plan-like conditioning signal.
  - A 33M model followed summary and word-list instructions together, a combination held out of training. The evidence is one qualitative example; no score is given.
  - The abstract says models "below 10 million total parameters" write fluent, consistent stories.
  - Single-prompt GPT-4 scores (Plot / Consistency, out of 10): 1M 8-layer 4/6; 8.3M 8-layer 6/8; 33M 4-layer 8/9; **21M 1-layer 6/4**. Depth matters for following instructions.
  - [unverified] A claim of an ~80M "largest" model was not confirmed.
- **Learning to Reason for Long-Form Story Generation** (Gurung and Lapata, COLM 2025), https://arxiv.org/abs/2503.22828 (details: https://arxiv.org/html/2503.22828):
  - Qwen2.5-7B-Instruct-1M is trained with GRPO to write a plan or reasoning trace before the next chapter. The reward is the gain in likelihood of the gold chapter (VR-CLI).
  - Human Bradley-Terry preference for RL over SFT: overall 90.0% (plot 89.5%). RL over base-reasoning: 64.7% overall.
  - Only 20 judgements per comparison. **At 3B "the effect is smaller"**, and annotators preferred the untrained base-reasoning model on creativity and language.
- **TPO / Thinking LLMs** (Wu et al. 2024), https://arxiv.org/abs/2410.10630 (details: https://arxiv.org/html/2410.10630):
  - Llama-3-8B-Instruct. Prompting it to think *without training* hurt: AlpacaEval LC 24.9 → 17.3, Arena-Hard 20.6 → 14.1.
  - After preference training on thoughts (the judge sees only the answer): 52.5 / 37.3, against 48.4 / 33.0 for the same training without thoughts.
- Small fine-tuned writer without thinking, https://arxiv.org/abs/2409.11547: fine-tuned BART-large scored 2.11 against 1.85 for human writers on short fiction (68 raters, a 14% relative gain).
- **Plan-then-story under 100M:** I found **no paper that directly measures plan-then-story vs direct story at <100M on a decoder-only LM** [gap]. The closest evidence is plan-and-write (small LSTMs, 2019) and TinyStories-Instruct (summary-conditioned, 33M, qualitative only).

---

## 5. Latent or hidden thinking

- **Pause tokens** (Goyal et al., ICLR 2024), https://arxiv.org/abs/2310.02226 (details: https://ar5iv.labs.arxiv.org/html/2310.02226):
  - Decoder-only 1B and 130M models, pretrained on C4 for 200B tokens, with 10 or 50 `<pause>` tokens.
  - With pauses in *both* pretraining and finetuning, the 1B model won 8 of 9 tasks: SQuAD EM +18%, CommonSenseQA up to +8%, GSM8K 8.5% vs 7.5%.
  - **130M: won 6 of 9 tasks, with no SQuAD gain.**
  - **Pauses added only at finetuning: "only lukewarm gains, and even hurts in GSM8k".** Filler "..." at inference alone gave no gain.
- **Let's Think Dot by Dot** (Pfau et al. 2024), https://arxiv.org/abs/2404.15758: filler tokens can replace CoT only on specific algorithmic tasks, and learning to use them "requires specific, dense supervision to converge".
- **Quiet-STaR** (Zelikman et al. 2024), https://arxiv.org/abs/2403.09629 (details: https://arxiv.org/html/2403.09629):
  - Mistral 7B with continued pretraining on OpenWebMath. Zero-shot GSM8K 5.9% → 10.9%, CommonsenseQA 36.3% → 47.2%. Thoughts were 8–16 tokens.
  - "substantial overhead, generating many tokens before generating every additional token."
  - Tested only on 7B and never from scratch. Trained on 8×H100.
- **Coconut** (Hao et al. 2024), https://arxiv.org/abs/2412.06769 (details: https://arxiv.org/html/2412.06769):
  - A "pre-trained GPT-2" ([unverified] the size is not stated on the page; likely 124M).
  - GSM8K: CoT **42.9%**, Coconut 34.1%, no-CoT 16.5%, pause tokens 16.4%.
  - ProsQA (graph search): Coconut 97.0% vs CoT 77.5%.
  - Needs a multi-stage curriculum, with the optimiser reset at each stage. **It does not beat text CoT on math.**
- **Recurrent depth** (Geiping et al. 2025), https://arxiv.org/abs/2502.05171 (details: https://arxiv.org/html/2502.05171):
  - 3.5B parameters, 800B tokens, mean training recurrence r = 32, trained on up to 4,096 AMD MI250X GPUs (Frontier).
  - GSM8K CoT strict/flexible: r=32 gives 34.80/42.08; r=1 gives 0.00/0.00.
  - At the 180B-token checkpoint, r=32 gave only 9.02/10.24.
  - Two failed large runs: hidden-state collapse, then the model ignoring its recurrent state. The paper says small-scale experiments worked with most init schemes.
- Answer to Q5: none of these has shown benefits at small scale *without* matching pretraining.
  - Pause tokens need them in pretraining.
  - Coconut lags text CoT on math.
  - Quiet-STaR and recurrent depth need 7B or 800B-token budgets.
  - **[inference]** Not a good bet for a free-GPU 30M story model, except pause tokens if we pretrain from scratch again anyway. That is a cheap ablation, but expect small effects.

---

## 6. Self-check and reflection at small scale

- **Self-Refine** (Madaan et al. 2023), https://arxiv.org/abs/2303.17651 (details: https://arxiv.org/html/2303.17651):
  - About +20% absolute on average with GPT-3.5/GPT-4.
  - **Vicuna-13B "was not able to consistently generate the feedback in the required format"**. It "either repeated the same output or generated a hallucinated conversation".
  - It only improved (24.18% → 40.5% on math) when ChatGPT gave the feedback.
- **LLMs Cannot Self-Correct Reasoning Yet** (Huang et al., ICLR 2024), https://arxiv.org/abs/2310.01798: without external feedback, performance "at times... even degrades after self-correction".
- **Small LMs Need Strong Verifiers to Self-Correct** (Zhang et al. 2024), https://arxiv.org/abs/2404.17140: models ≤13B gain "when paired with a strong GPT-4-based verifier", with "limitations ... when using a weak self-verifier".
- **When Thinking Fails** (Li et al. 2025), https://arxiv.org/abs/2505.11423 (details: https://arxiv.org/html/2505.11423):
  - Across 15 models, CoT lowered IFEval. Instruction-level loose accuracy, no-CoT → CoT: Llama-3.2-1B 49.0 → 40.7; Llama-3.2-3B 70.4 → 61.9; Qwen2.5-1.5B 35.9 → 31.6; Qwen2.5-7B 63.6 → 57.7.
  - Cause: reasoning "diverts attention away from instruction-relevant tokens". It also over-focuses on content and neglects simple constraints such as word limits.
  - Classifier-selective reasoning recovers much of the loss.
  - **[inference]** This directly threatens length and required-word rules in our task.
- **Best-of-n with an outside checker:**
  - Large Language Monkeys (Brown et al. 2024), https://arxiv.org/abs/2407.21787: coverage grows log-linearly with samples, e.g. SWE-bench Lite 15.9% → 56% at 250 samples. **Without automatic verifiers**, majority voting and reward models plateau after several hundred samples.
  - Compute-optimal TTS (Liu et al. 2025), https://arxiv.org/abs/2502.06703: with a process reward model, "a 1B LLM can exceed a 405B LLM on MATH-500", and 0.5B beats GPT-4o (math only).
- Answer to Q6:
  - **Self-refinement does not work below ~13B** without an outside critic.
  - Best-of-n plus an external checker works. For our task the checker can be exact code (word count, required words, repetition, ending) plus a small learned reranker, as Re3 did with Longformer-Base.

---

## 7. CPU inference cost of thinking tokens (llama.cpp, GGUF)

- Hugging Face free "CPU Basic" Space: **2 vCPU, 16 GB RAM** (https://huggingface.co/pricing).
- Cortex-A76 ×4 at 2.4 GHz (Pi-5-class CM5), llama-bench decode tokens/s (https://pamir-ai.hashnode.dev/qwen-3-on-a-raspberry-pi-5-small-models-big-agent-energy):
  - Qwen3-0.6B Q8: **21.48** (4 threads) / **13.54** (1 thread)
  - Qwen3-0.6B BF16: 14.34 / 15.00
  - Qwen3-1.7B Q8: **8.69** / 5.14
  - Qwen3-1.7B Q4_K_M: 5.42 / 5.76
  - Qwen3-4B Q4_K_M: 4.00 / 2.48
  - This is a blog; prompt and context lengths were not stated.
- Raspberry Pi 5 8 GB, 4 threads, Q4_K_M, llama-bench (https://harpomaxx.github.io/post/2026-11-23-slips-summaries-rpi-part-1-inference/):
  - Qwen3-0.6B: 23.6 tokens/s at empty context, **13.3 at 2,048 tokens of context** (7.0 with flash attention on). The KV cache is about 115 KB per token.
  - Qwen3.5-0.8B: 13.7 → 13.0.
  - End-to-end server runs: Qwen3-0.6B wrote at 6.5 tokens/s and read at 87 tokens/s.
- AMD EPYC 7642, Qwen3-0.6B Q8_0, llama.cpp (https://agentspulse.github.io/tutorials/qwen3-0-6b-cpu-benchmark/): **16.63 tokens/s on 1 thread**, 51.08 on 4, levelling off at about 103 on 16 or more. No 2-thread figure.
- **[inference / estimate]** On 2 vCPU (often one physical core with SMT):
  - Qwen3-0.6B Q8 should decode at roughly 10–20 tokens/s, falling with context. Qwen3-1.7B: roughly 4–9 tokens/s.
  - A 250-token story plus a 500-token plan on 0.6B is about 40–75 s. A 2,000-token thinking trace is 2–4 minutes, which is not usable for a demo.
  - A ~30M custom model is about 20x smaller than 0.6B, so it should be much faster. Plans of 50–150 tokens would cost seconds.
  - Long R1-style thinking is out. Short plans are affordable.

---

## Things I could not verify
- Typical Qwen3 small-model thinking length on writing prompts (not published). It must be measured.
- Coconut's GPT-2 size (not stated on the page).
- Per-category TPO numbers (only in figures). Whether "creative writing" specifically gained is not stated.
- GKD's exact supervised-KD baselines (figures only).
- Whether the 3,385 / 576 token lengths in 2502.12143 refer to teacher data or student output.
- The LIMO sample count differs by version (800 in current HTML).
- No direct study of plan-then-story vs direct story for decoder-only models under 100M.
- CPU speeds come from third-party blogs. The 2-vCPU figures are extrapolated, not measured.
- Creative Writing v3 and WritingBench judge setup and scale were not checked.
