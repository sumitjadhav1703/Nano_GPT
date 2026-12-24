# Data research: corpora and mixes for a 300M–1B from-scratch story model

Date: 24 December 2026. Research by web and Hugging Face API only. No dataset files over a few MB were downloaded.

**Where this file lives.** The task asked for `/private/tmp/claude-501/s/202886283991/scratchpad/research-1b/data.md`. Plan mode was switched on during the work, so only this plan file could be written. The folder `research-1b/` exists and is empty. Copy this file there once plan mode is off. A 400-row sample of public Cosmopedia rows (`scratchpad/cosmo_rows.jsonl`, a few hundred KB) was saved before I noticed plan mode. It can be deleted.

Tags: **[verified]** read in the primary source (paper, card, licence, API). **[secondary]** a search summary or another party's report. **[estimate]** my calculation, with the method stated. **[unverified]** memory or unconfirmed claim. **[project]** measured by this project, from `docs/`.

Token estimates use about 4.2 characters or 0.75 words per token for a 32K-class English BPE **[estimate]**. With the project's 4,096 tokenizer, multiply by about 1.3–1.5 **[estimate]**.

---

## 0. The 12 findings that matter most

1. **Compute, not data, is the limit.** There are about 9–15B unique tokens of story-like text with usable licences, plus trillions of general tokens. A 20–30B-token run never needs more than 4 epochs of any story source (§1, §6) **[estimate]**.
2. **Synthetic generation on free GPUs cannot make pretraining data.** At the measured 2,700 tasks per hour on two T4s, 1B tokens of new stories take about 1,230 GPU-hours, roughly 41 weeks of quota (§4.3) **[estimate from project data]**. Use the teacher for SFT and annealing data (≤0.1–0.3B tokens) only.
3. **Instruction backtranslation is the cheap path to request→story pairs.** Write the *request* for an existing human or open-model story, so the model's output is short. SimpleStories' metadata and TinyStoriesInstruct's headers give millions of pairs with no LLM at all (§4.5).
4. **Small rephrasers are enough for rephrased pretraining text.** The FinePhrase paper found that "increasing the size of the generator model beyond 1B parameters provides no additional benefit", and that the prompt matters most ([arXiv 2604.13977](https://arxiv.org/abs/2604.13977)) **[verified]**. For *unusual story requests*, the project found the opposite: Qwen3-8B-AWQ gave 23/130 usable stories against 103/130 for 14B **[project]**.
5. **Anneal on domain data at the end.** Upsampling domain data in the last 10–20% of training gave +6.9 MMLU and +8.3 GSM8K at 7B/1T ([arXiv 2406.03476](https://arxiv.org/abs/2406.03476)) **[verified]**. MiniCPM: high-quality and SFT data in a 10% decay lifted GSM8K from 27.7 to 42.3 at 2.4B ([arXiv 2404.06395](https://arxiv.org/html/2404.06395v3)) **[verified]**. OLMo 2, SmolLM2 and SmolLM3 all do this.
6. **Keep 45–55% general text in the main phase and ≥25% in the anneal.** BloombergGPT used 363B domain and 345B general tokens and kept its general scores ([arXiv 2303.17564](https://arxiv.org/abs/2303.17564)) **[verified]**. RegMix found web corpora, not Wikipedia, correlate best with downstream scores ([arXiv 2407.01492](https://arxiv.org/abs/2407.01492)) **[verified]**. Replay prevents forgetting ([arXiv 2403.08763](https://arxiv.org/abs/2403.08763)) **[verified]**.
7. **Epochs.** Up to 4 epochs is about as good as unique data. Gains continue to about 16 epochs. The fitted R_D* is 15.4 ([arXiv 2305.16264](https://arxiv.org/html/2305.16264v4)) **[verified]**. SmolLM2 stayed near 4–5 epochs **[verified]**.
8. **The best licence-clean story sources** are SimpleStories (MIT, gpt-4o-mini), TinyStories GPT-4 cleaned (CDLA-Sharing-1.0, which puts no obligations on trained models), Cosmopedia v1 stories and v2 (Mixtral; Apache-2.0 / ODC-BY), and Project Gutenberg children's books (public domain in the US; 9,454 English children-related titles in the 20 Dec 2026 catalog).
9. **Avoid** WritingPrompts (Reddit users' copyright and Reddit terms), every Claude- or Gemini-written set (several popular "creative writing" sets are), Nemotron-CC (gated NVIDIA terms, inherited Qwen/DeepSeek terms), and cardless dumps (`Geralt-Targaryen/synthetic-stories`, `PinkPixel/Story-Writing`).
10. **Generator licences in Dec 2026.** Qwen3 to Qwen4-35B-A3B, Gemma 4 and gpt-oss are Apache-2.0. DeepSeek V4.x is MIT. Gemma 1–3 terms count a model trained on Gemma outputs as a "Model Derivative". Llama 3.x requires "Llama" at the start of the model name.
11. **Tokenizer.** The 4,096 vocabulary was right at 35M on simple stories. At 0.3–1B on mixed web+story text, use a 24K–32K byte-level BPE trained on the final mix. It stays uint16, uses about 30% fewer tokens per word and leaves embeddings under 10% of parameters **[estimate; §5.3]**.
12. **Pack whole documents and mask across documents.** Best-fit packing: +16.8% context following, −58.3% closed-domain hallucination ([arXiv 2404.10830](https://arxiv.org/abs/2404.10830)) **[verified]**. Intra-document masking removes distraction from earlier documents ([arXiv 2402.13991](https://arxiv.org/abs/2402.13991); SmolLM3) **[verified]**. The project already packs whole documents **[project]**; add document masking.

---

## 1. Story corpora

### 1.1 Synthetic children's stories

- **TinyStories** `roneneldan/TinyStories`. 2,141,709 rows (train 2,119,719 plus valid) ([HF size API](https://datasets-server.huggingface.co/size?dataset=roneneldan/TinyStories)) **[verified]**. Files: `TinyStories-train.txt` 1.92 GB, `TinyStoriesV2-GPT4-train.txt` 2.23 GB ([tree](https://huggingface.co/api/datasets/roneneldan/TinyStories/tree/main)) **[verified]**. Made by GPT-3.5 and GPT-4 from 3 random words (verb, noun, adjective) out of about 1,500 words, plus random features: dialogue, plot twist, bad ending, moral, foreshadowing, conflict ([arXiv 2305.07759v2](https://arxiv.org/html/2305.07759v2)) **[verified]**. Licence CDLA-Sharing-1.0 ([card](https://huggingface.co/datasets/roneneldan/TinyStories)) **[verified]**. That licence's §3.5 says "This Agreement imposes no obligations or restrictions on Your Use or Publication of Results" ([cdla.dev](https://cdla.dev/sharing-1-0/)) **[verified]**.
  - Quality: 320,241 exact duplicates in v1 train, about 15% ([TinyStories-Tiered card](https://huggingface.co/datasets/MehTheHedgehog/TinyStories-Tiered)) **[verified]**. 59% of stories contain "Once upon a time" (SimpleStories paper, via search) **[secondary]**. The GPT-3.5 part is weaker **[verified, card]**.
  - Use the cleaned GPT-4 set **`karpathy/tinystories-gpt4-clean`**: 2,732,634 stories, about 2.19B characters, ASCII only, no duplicates, CDLA-Sharing-1.0 ([card](https://huggingface.co/datasets/karpathy/tinystories-gpt4-clean)) **[verified]**. That is about 0.52B tokens **[estimate]**. `delphi-suite/stories` has the same row count, so it is a copy **[estimate]**.
  - OpenAI's usage policy bars using outputs to build substitutes for OpenAI services ([policy](https://openai.com/policies/usage-policies/)) **[secondary]**. It binds whoever generated the text. A children's-story model is not a substitute. **Low risk; record it.**
- **TinyStoriesInstruct** `roneneldan/TinyStoriesInstruct`. `TinyStories-Instruct-train.txt` is 2.66 GB, 21,974,061 lines **[verified]**. Format: `Features: Dialogue` / `Words: quit, oak, gloomy` / `Summary: …` / (`Random sentence: …`) / `Story:` **[verified, sample rows]**. That is about 2.5M request→story pairs and about 0.6B tokens **[estimate]**. The card states no licence **[verified]**; the parent set is CDLA-Sharing. **This is the cheapest ready-made constraint data**, and it matches the "Words / Summary / Features" kind of request.
- **SimpleStories** `SimpleStories/SimpleStories`. Train 2,115,696, test 21,371. MIT. ASCII only. Metadata columns: topic, theme, style, feature, grammar, persona, initial word type and letter, word count, readability ([card](https://huggingface.co/datasets/SimpleStories/SimpleStories)) **[verified]**. Generator gpt-4o-mini-2024-07-18. Mean length 224.6 ± 103.8 words against TinyStories' 175.4. Seeds: theme 63, topic 48, style 23, narrative feature 25, grammar 31 (in 50% of stories), persona 23 (33%), paragraphs 1–9. Template rate 88.9 against 100 for TinyStories ([arXiv 2504.09184v3](https://arxiv.org/html/2504.09184v3)) **[verified]**. About 475M words, so about 0.6B tokens **[estimate]**. The metadata can be turned into request→story pairs without an LLM.
- **Cosmopedia v0.1** `HuggingFaceTB/cosmopedia`. 30M files and 25B tokens in all, made by Mixtral-8x7B-Instruct ([card](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia)) **[verified]**. Apache-2.0 **[verified, API]**.
  - The `stories` split has 4,992,964 rows ([size API](https://datasets-server.huggingface.co/size?dataset=HuggingFaceTB/cosmopedia)) **[verified]**. Seeds came from UltraChat "questions about the world" and OpenHermes2.5 ([blog](https://huggingface.co/blog/cosmopedia)) **[verified]**.
  - In my 400-row sample: story_reddit 113, story_children 99, story_life_lessons 95, story_morality 54, story_forums 39. Audiences: general 301, young_children 99. Mean `token_length` (Mistral tokenizer): children 518, reddit 715, life_lessons 814, forums 730, morality 641 **[verified sample, n=400]**.
  - So the split is about 3.4B tokens, of which story_children is about 1.24M docs and 0.64B tokens **[estimate, n=400]**.
  - The `prompt` column holds the full generation request, for example "Write an educational story (3-5 paragraphs) targeted at young children using simple words…" **[verified]**. That makes request→story pairs. Decontamination used 10-grams plus `difflib` ratio > 0.5, and under 1% duplicates were found via MinHash **[verified, blog]**.
- **Cosmopedia v2** (in `HuggingFaceTB/smollm-corpus`, ODC-BY): 39,134,000 docs, about 28B tokens, 34,000 BISAC-based topics, seeds from FineWeb. Audience: 40% middle school, 30% college, 30% other ([SmolLM blog](https://huggingface.co/blog/smollm); [API](https://huggingface.co/api/datasets/HuggingFaceTB/smollm-corpus)) **[verified]**.
  - Sample of 400: story formats 57/400 (14%). Audience `children` 24 and `young_children` 14 (9.5%) **[verified sample, n=400]**.
  - That suggests about 5.5M story docs, about 3.5B tokens **[estimate, rough]**.
  - In SmolLM v1 ablations, stories "seemed to help with common sense benchmarks" **[verified, blog]**.
- **`ajibawa-2023/Children-Stories-Collection`**: 896,668 rows, Apache-2.0, "especially meant for Young Children". **`General-Stories-Collection`**: 1,293,468 rows ([size API](https://datasets-server.huggingface.co/size?dataset=ajibawa-2023/Children-Stories-Collection); [card](https://huggingface.co/datasets/ajibawa-2023/Children-Stories-Collection)) **[verified]**.
  - The generator is not stated. The prompts are the Cosmopedia templates **[verified sample]**.
  - Run MinHash dedup against Cosmopedia before use. Low priority.
- **`eventvoid/fairy-tales-250k`**: MIT, five 10-valued slots (hero, setting, problem, helper, lesson), median 53 words, about 5K vocabulary. About 7% share near-identical endings ([card](https://huggingface.co/datasets/eventvoid/fairy-tales-250k)) **[verified]**. Generator not stated. Too narrow; at most a small constraint-SFT seed.
- **Avoid or ignore:**
  - `BILGEM-AI/BILGE-Synthetic-Stories`: Turkish **[verified sample]**.
  - `Geralt-Targaryen/synthetic-stories`: 4M rows, no card **[verified]**. Unknown provenance.
  - `SicariusSicariiStuff/Short_Stories_ShareGPT`: 2,745,100 GPT-4 stories **[verified card]**. Very likely TinyStoriesV2 repackaged **[estimate]**.
  - `PinkPixel/Story-Writing`: 1.2M "[WP]" items, provenance unclear **[verified card]**.
  - Claude-written: `Gryphe/Opus-WritingPrompts`, `Crownelius/Creative-Writing-Sonnet4.6-*`, `SLoonker/RL-Claude-*`. Gemini-written: `Crownelius/Creative-Writing-Gemini3Pro-2700x` (names from the [HF search](https://huggingface.co/api/datasets?search=creative-writing&sort=downloads)) **[verified names]**. **Forbidden by our rules.**

### 1.2 Human-written stories and books

- **Project Gutenberg children's books.** The official catalog (`pg_catalog.csv`, 20 Dec 2026, [link](https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv.gz)) has 79,823 rows and 62,013 English texts. **9,454** match "juvenile / children / young adult / fairy tales" in Subjects or Bookshelves. 6,346 are in "Category: Children & Young Adult Reading". Others: "Children's Book Series" 505, "Children's Fiction" 334, "Children's Literature" 265, "Children's Picture Books" 173, "Children's Myths, Fairy Tales, etc." 49 **[verified, my count]**.
  - At about 45K words per book that is about 0.4B words, or about 0.55B tokens **[estimate]**.
  - Text source: `common-pile/project_gutenberg` (71,810 English public-domain docs, 26.2 GB UTF-8; [card](https://huggingface.co/datasets/common-pile/project_gutenberg)) **[verified]**, about 6.5B tokens in all **[estimate]**. Join it to the catalog by book ID.
  - `sedthh/gutenberg_english` (48,284 books with a METADATA string, MIT label) **[verified API]** is an alternative.
  - The language is dated. Filter slurs and stereotypes.
- **PG-19** `deepmind/pg19`: 28,602 train books published before 1919, 1,973,136,207 word tokens in train, Apache-2.0. It has no subject metadata. Its authors warn about "dated linguistic style" ([GitHub](https://github.com/google-deepmind/pg19)) **[verified]**. It overlaps the Common Pile Gutenberg set.
- **LoC-PD-Books** `storytracer/LoC-PD-Books`: 140,000 books, about 8B words, CC0, OCR ([US-PD-Books card](https://huggingface.co/datasets/storytracer/US-PD-Books)) **[verified]**. OCR quality unknown. Only for the long-text share.
- **BabyLM**: the 2024 Strict corpus (100M words) has CHILDES 29M, Gutenberg children's stories 26M, OpenSubtitles 20M, Simple Wikipedia 15M, BNC dialogue 8M and Switchboard 1M ([arXiv 2412.05149](https://arxiv.org/html/2412.05149v1)) **[verified]**. HF mirrors: `BabyLM-community/babylm-eng` (gated auto), `deven367/babylm-100M-children-stories` **[verified API]**. CHILDES and OpenSubtitles have their own terms **[unverified]**. Only the Gutenberg part is useful, and our catalog filter is bigger.
  - Findings: building better datasets helped scores (β=4.8, p<0.05). Curriculum learning did not help (β=−3.6, n.s.). Training FLOPs correlated with scores (β=2.7). A synthetic "TinyStories-style" entry had no clear result. Standard BPE beat phoneme and grapheme tokenizers **[verified, 2412.05149]**.
  - "What Should Baby Models Read?": TinyStories was worst on BLiMP at 44M, and Gutenberg was best at ≥97M (summarised in `docs/research/notes/pretraining-on-free-hardware.md`) **[project-verified]**.
- **WritingPrompts** (Fan et al. 2018): about 300K stories for 97,223 prompts from r/WritingPrompts. HF mirror `euclaise/writingprompts` has 303,358 rows with an "MIT" label ([search](https://arxiv.org/abs/1805.04833); API) **[verified rows / secondary licence]**. Users keep copyright, and later papers avoid redistributing the text because of Reddit's terms **[secondary]**. **Avoid.** Adult content is also common **[unverified]**.
- **ROCStories**: 98,159 five-sentence stories. Free, but you must fill in a form ([Rochester](https://www.cs.rochester.edu/nlp/rocstories)) **[secondary]**. About 6M tokens **[estimate]**. Eval or tiny SFT only.
- **FairytaleQA** `WorkInTheDark/FairytaleQA`: 278 stories, 10,580 QA pairs, Apache-2.0 **[verified card]**. Eval only.
- **Children's Book Test** `cam-cst/cbt`: GFDL. Built from 108 Gutenberg children's books. The configs are cloze questions **[verified API / unverified book count]**. Skip, since Gutenberg already covers it.

---

## 2. General-knowledge corpora

| Corpus | Size | Licence | Notes |
|---|---|---|---|
| FineWeb-Edu `HuggingFaceFW/fineweb-edu` | 1.3T tokens from FineWeb (15T, 96 CC snapshots) ([arXiv 2406.17557](https://arxiv.org/abs/2406.17557)) **[verified]**. Samples 10BT (9.67M rows), 100BT, 350BT **[verified]** | ODC-BY | Best for knowledge (MMLU 33→37%, ARC 46→57% against FineWeb at 1.71B/350B) **[project-verified]**. `smollm-corpus` dedup version: 220B tokens, 190M docs **[verified]** |
| DCLM-baseline `mlfoundations/dclm-baseline-1.0` | 4T tokens, 3B docs, 7.2 TB ([card](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0)) **[verified]** | CC-BY-4.0 | fastText filter trained on OpenHermes 2.5 and ELI5. Wins HellaSwag and CommonsenseQA in SmolLM2 ablations **[verified]**. SmolLM2-360M/135M used DCLM filtered by the FineWeb-Edu classifier **[verified]** |
| Cosmopedia v2 (non-story) | about 24B tokens **[estimate: 28B − stories]** | ODC-BY / Mixtral | Simple-language textbooks: facts written in a style a story model can learn |
| FineWiki `HuggingFaceFW/finewiki` | `en`: 6,614,655 pages, 37.7 GB. `simple`: 265,299 pages, 0.52 GB (Aug 2025) ([size API](https://datasets-server.huggingface.co/size?dataset=HuggingFaceFW/finewiki)) **[verified]** | CC-BY-SA-4.0 + GFDL | Simple English ≈ 40–60M tokens **[estimate]**. Attribution and share-alike apply to redistributing *text*, not weights **[unverified legal]** |
| FinePhrase `HuggingFaceFW/finephrase` | about 486B tokens. SmolLM2-1.7B rephrasings of FineWeb-Edu as FAQ, math, table and tutorial ([card](https://huggingface.co/datasets/HuggingFaceFW/finephrase); [arXiv 2604.13977](https://arxiv.org/abs/2604.13977)) **[verified]** | ODC-BY | Structured formats beat curated web and WRAP **[verified]**. Little narrative. Optional 0–5% |
| OLMo 2 mix 1124 | 3.90T tokens, >95% DCLM ([arXiv 2501.00656](https://arxiv.org/html/2501.00656)) **[verified]** | ODC-BY | Dolmino-1124 HQ pool 832.6B (DCLM top 7% with FineWeb-Edu ≥2, FLAN 17B, peS2o, Wikipedia, StackExchange) **[verified]** |
| Dolma 3 / Dolmino-3 (OLMo 3) | `dolma3_mix-6T`, `dolma3_dolmino_mix-100B-1125` ([card](https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1125)) **[verified existence]** | ODC-BY | The Dolmino-3 pool includes "Gemini Reasoning Traces", **so exclude that part** **[verified]** |
| Nemotron-CC | 6.3T tokens, with 4× DCLM's unique real tokens ([arXiv 2412.02595](https://arxiv.org/abs/2412.02595)) **[verified]**. v2: 3.36T real English + 1.26T synthetic **[secondary]** | NVIDIA agreement, gated. Synthetic parts carry Qwen/DeepSeek terms **[secondary]** | **Skip**: gated terms, and the rephrasers are third-party models |
| TxT360 `LLM360/TxT360` | about 5T globally deduplicated tokens, "15T+" with its upsampling recipe ([card](https://huggingface.co/datasets/LLM360/TxT360/blob/refs%2Fpr%2F2/README.md)) **[secondary]** | ODC-BY | Not needed at our scale |
| Ultra-FineWeb, Essential-Web, FinePDFs | exist; Apache-2.0 / ODC-BY **[verified API only]** | | Not assessed |

---

## 3. What recent small models did

- **SmolLM2** ([arXiv 2502.02737](https://arxiv.org/html/2502.02737)) **[verified]**.
  - 1.7B on 11T tokens in four stages, WSD schedule, peak LR 5e-4, 10% linear decay to 0.
  - Stage 1 (0–6T): FineWeb-Edu/DCLM 60/40, code ≤10%, no math. Stage 2: 75% web, 20% code, 5% math.
  - Stage 3 (8–10T): web 40/60 FineWeb-Edu/DCLM, math about 10%.
  - Stage 4 decay (10–11T): web 58%, Stack-Edu 24%, math 14%, Cosmopedia v2 4%.
  - Context extension in the last 75B tokens: 40% long documents, including Dolma books 20%.
  - 360M on 4T and 135M on 2T in a single stage, LR 3e-3, 20% decay, with Cosmopedia from the start.
  - Epoch rule: stay near Muennighoff's 4–5. FineMath plateaued after about 80B tokens (about 10 epochs).
  - Tokenizer 49,152, trained on 70% FineWeb-Edu and 15% Cosmopedia v2.
- **SmolLM3** 3B ([blog](https://huggingface.co/blog/smollm3)) **[verified]**.
  - 11.2T tokens. Stage 1: web 85%, code 12%, math 3%. Stage 2: 75/15/10. Stage 3 decay: 63/24/13.
  - WSD, LR 2e-4, decay over the last 10%.
  - Intra-document masking, NoPE in every 4th layer, GQA with 4 groups, no weight decay on embeddings.
  - Mid-training: 100B long-context tokens and 35B reasoning tokens ×4 epochs. SFT 1.8B tokens ×4 epochs with BFD packing and loss masked on user turns.
- **OLMo 2** ([arXiv 2501.00656](https://arxiv.org/html/2501.00656)) **[verified]**.
  - Mid-training uses 5–10% of training FLOPs with LR linearly decayed to 0, on 50/100/300B Dolmino mixes.
  - 7B (50B tokens): web + math raised OLMES MCF from 69.6 to 75.7 and GSM* from 28.5 to 52.0. Web alone left GSM* flat, so **the anneal teaches what its data contains**.
  - "Microannealing" tests one data source cheaply by annealing a checkpoint on it.
  - Model soups of 3–4 anneal runs for 7B and larger. **The 1B used a single 50B run with no soup.**
- **Llama 3.2 1B/3B**: "up to 9 trillion tokens". Pruned from 8B, then logits from Llama 3.1 8B/70B used as token-level targets during pretraining ([card](https://huggingface.co/meta-llama/Llama-3.2-1B)) **[verified]**.
  - Llama 3 tests a dataset by annealing a half-trained 8B to LR 0 on 40B tokens: 30% new data, 70% the default mix. Annealing raised GSM8K by 24.0% and MATH by 6.4% on 8B ([arXiv 2407.21783](https://arxiv.org/pdf/2407.21783)) **[secondary]**.
- **Qwen3**: about 36T tokens. S1 >30T at 4K context. S2 +5T more knowledge-heavy (STEM, code, reasoning). S3 long context to 32K. Synthetic textbooks, QA and code from Qwen2.5-Math and Coder ([blog](https://qwenlm.github.io/blog/qwen3/)) **[verified]**.
- **MobileLLM-R1** (950M): 4.2T tokens resampled from about 2T high-quality tokens in two phases. FineWeb-Edu is 63.75% of phase 1 and 54.83% of phase 2 ([arXiv 2509.24945](https://arxiv.org/pdf/2509.24945)) **[secondary]**.
  - MobileLLM-125M: "deeper and thinner" wins; 30 layers × 576 (`docs/research/notes/pretraining-on-free-hardware.md`) **[project-verified]**.
- **MiniCPM**: WSD with a 10% decay is enough, and 2.5% falls short. Adding high-quality and SFT data in the decay raised 2.4B MMLU from 44.6 to 50.9 and GSM8K from 27.7 to 42.3. For 1.2B, GSM8K *fell* from 34.4 to 31.8 while C-Eval rose from 41.2 to 49.1. The data-to-model ratio is about 192 tokens per parameter ([arXiv 2404.06395v3](https://arxiv.org/html/2404.06395v3)) **[verified]**.
- **Domain upsampling** ([arXiv 2406.03476](https://arxiv.org/abs/2406.03476)) **[verified]**: tested 5–30% of training. **10–20% is best.** 7B/1T: +6.90 MMLU, +8.26 GSM8K, +6.17 HumanEval.
- **Continual pretraining** ([arXiv 2403.08763](https://arxiv.org/abs/2403.08763)) **[verified]**: LR re-warm, re-decay and replay of old data match retraining from scratch (tested at 405M and 10B).
- **RegMix** ([arXiv 2407.01492](https://arxiv.org/abs/2407.01492)) **[verified]**: 512 proxy models of 1M parameters, 1B tokens each, plus a regression. The chosen mix beat 64 alternatives for a 1B model on 25B tokens, and beat human-chosen mixes up to 7B.
- **TinyStories** ([arXiv 2305.07759v2](https://arxiv.org/html/2305.07759v2)) **[verified]**: instruction following depends more on *layers*; coherence and facts depend more on width. One layer cannot follow instructions; two layers partly can.
- **SimpleStories**: their own 4,096 WordPiece tokenizer beat GPT-2's by +26.7 coherence and +27.5 quality at the same size **[verified]**.
- **Data-constrained scaling** ([arXiv 2305.16264v4](https://arxiv.org/html/2305.16264v4)) **[verified]**: ≤4 epochs give negligible loss change. Useful gains continue to about 16 epochs (R_D* = 15.39). Up to 50% code did not hurt natural-language tasks. Perplexity filtering helped; dedup did not.
- **Physics of LMs 3.3**: junk dilutes knowledge capacity, and a domain token at the start of the useful data cuts the loss from 20× to 2× (project notes) **[project-verified]**. **Prepend a source tag to each document.**
- **WRAP** ([arXiv 2401.16380](https://arxiv.org/abs/2401.16380)) **[verified]**: real + rephrased text gave about a 3× pretraining speed-up on C4 and >10% better perplexity.

**General vs domain share: synthesis [estimate, judgement].**
- No paper tests a children's-story specialist at 0.3–1B. The evidence points to a **main phase with roughly half general text** (BloombergGPT ~49% general; SmolLM2 and MobileLLM ≥55–85% web).
- Then a **domain-heavy anneal in the last 15–20%** with **≥25% general replay**.
- Commonsense (DCLM, Cosmopedia stories) helps stories, so do not use only FineWeb-Edu.
- Choose the exact ratio with small proxies (RegMix style) and microanneals, not by guessing.

---

## 4. Synthetic data with free open models

### 4.1 Licences of generators (December 2026)

| Model family | Licence | Rule on training other models with outputs |
|---|---|---|
| Qwen3-14B (current teacher) | Apache-2.0 ([LICENSE](https://huggingface.co/Qwen/Qwen3-14B/blob/main/LICENSE)) **[verified]** | None. Apache §6 lets you name the origin |
| Qwen3.5 (0.8/2/4/9/27B), Qwen3.6-27B/35B-A3B, Qwen3.8-27B, Qwen4-35B-A3B | Apache-2.0 (HF tags) **[verified tags]**. Qwen3.8-Flash-Next and 2.4T-A95B are "other" **[verified tags]** | None for the Apache models |
| Gemma 4 (E2B, E4B, 12B, 26B-A4B, 31B), Apr 2026 | Apache-2.0 ([Google OSS blog](https://opensource.googleblog.com/2026/03/gemma-4-expanding-the-gemmaverse-with-apache-20.html); tags) **[verified]** | None stated. On Turing, the head_dim-512 kernel fails on stock vLLM (project notes) **[secondary]** |
| Gemma 1–3, 3n | Gemma Terms ([terms](https://gemma.ai/resources/terms/)) **[verified]** | **A model trained on Gemma "synthetic data Outputs" is a Model Derivative.** You must pass on the use restrictions and include a notice. Avoid |
| Llama 3.x | Community licence ([3.3](https://dev.meta.ai/llama/llama3_3/license)) **[verified]** | Name must start with "Llama", plus "Built with Llama". Avoid |
| gpt-oss-20b/120b | Apache-2.0, plus a usage policy that only says to comply with applicable law ([policy](https://github.com/openai/gpt-oss/blob/main/USAGE_POLICY)) **[verified]**. 21B total, 3.6B active, MXFP4, fits 16 GB **[verified]** | None stated |
| DeepSeek V4/V4.1 | MIT (tags) **[verified tags]** | None. Too big for T4s |
| Mistral Large 4, NemoChonk | "other" **[verified tags]** | Check before use |
| Mixtral-8x7B (Cosmopedia generator) | Apache-2.0 **[unverified here]** | — |
| OpenAI API models (TinyStories, SimpleStories) | ToS: no outputs for building substitutes **[secondary]** | Binds the generating party. Low risk for us |
| Claude, Gemini | — | **Excluded by project rule** |

### 4.2 Free APIs (only for small audits)

- **OpenRouter `:free`**: 20 RPM. 50 requests a day, or 1,000 a day after ≥10 credits purchased in total ([docs](https://openrouter.ai/docs/api-reference/limits)) **[verified]**. Terms depend on the underlying provider **[unverified]**.
- **Groq**: the published table is for the *Developer* plan. Qwen3.8-27B and gpt-oss: 10 RPM, 100 RPD, 8K TPM, 200K TPD ([docs](https://console.groq.com/docs/rate-limits)) **[verified]**. Free-plan values are only shown in the console.
  - Services Agreement: "Outputs are Customer Data". Customer keeps the IP. §6.3(e) bans using the service to build products that compete with Groq's *cloud services*. No clause bars training models on outputs ([agreement](https://console.groq.com/docs/legal/services-agreement)) **[verified]**.
- **Cerebras**: $5 of free-trial credit. `qwen-3.8-27b` 300 RPM, 150K uncached TPM, no daily cap. `gpt-oss-120b` 5 RPM, 1M TPD ([docs](https://inference-docs.cerebras.ai/support/rate-limits)) **[verified]**. That is credit, not an unlimited free tier.
- **NVIDIA build.nvidia.com**: trial "for evaluation and prototyping", with unpublished per-model limits replacing credits ([forum](https://forums.developer.nvidia.com/t/api-credits-for-build-nvidia-com/306633)) **[secondary]**.
- **Mistral free tier**: about 1 rps, 500K TPM and 1B tokens a month, with opt-in data training, per third parties ([help](https://help.mistral.ai/en/articles/225174-what-are-the-limits-of-the-free-tier)) **[secondary/unverified]**.
- **Verdict**: the project's existing note already concluded that APIs give only about 50–300 tasks a day (`docs/research/notes/free-teachers-and-judges.md`) **[project]**.

### 4.3 Self-hosting throughput and budget

- **Measured** (`docs/version-2.md`) **[project]**:
  - Qwen3-14B-AWQ on vLLM 0.32: 118 tok/s per T4. `teacher-4` did 220 tasks in 292 s on two T4s, about 2,700 tasks an hour, with 89/110 usable.
  - Qwen3-8B-AWQ: 174 tok/s per T4 but 23/130 usable. Qwen3-4B/8B on vLLM 0.10.2: about 24 tok/s.
- **Budget** **[estimate]**: 30 T4-hours a week ≈ 15 pair-hours × 2,700 ≈ 40K tasks a week, using the whole GPU quota. At about 300 output tokens each, that is about 12M tokens a week. **1B tokens would need about 83 weeks of quota.**
  - TPU v5e-8 with vLLM-JAX at 1,500–3,500 tasks an hour × 20 h is 30–70K tasks a week (project estimate, unmeasured). That is ≤20M tokens a week.
  - **So synthetic data is for SFT and annealing, not pretraining.**
- **Small rephraser path** **[estimate]**: a ≤2B model (Qwen3.5-2B or SmolLM2-1.7B, both Apache-2.0) in fp16 on a T4 should give roughly 10× the 14B tokens per second. That is about 0.1–0.3B tokens a week, enough for a rephrased "explain it as a children's story" anneal slice. Measure first.

### 4.4 Diversity methods (with evidence)

- **Attribute seeds**: TinyStories uses 3 words + features. SimpleStories uses 7 seed axes and was more diverse than TinyStories by a GPT-4o judge, n-grams, Self-BLEU and compression ratio **[verified]**.
- **Seed documents + audience + style**: Cosmopedia, with <1% MinHash duplicates. It also generated a few hundred samples per prompt to find and ban stock openers **[verified]**.
- **Personas**: Persona Hub has 1B web-mined personas ([arXiv 2406.20094](https://arxiv.org/abs/2406.20094)) **[verified]**.
- **Homogeneity warning**: LLM stories are more alike than human ones, and frontier models "converge on a 'mean' generic narrative". **Negative prompting and temperature did not fix it** ([arXiv 2606.17350](https://arxiv.org/abs/2606.17350)) **[verified abstract]**. So use seeds, several generator families, and human-written stories through backtranslation.
- **Measure** template rate, Self-BLEU, compression ratio and 4-gram diversity on every batch (the SimpleStories metrics) **[verified]**.

### 4.5 Instruction backtranslation for request→story pairs (recommended)

- Method: generate the instruction for an existing document, then self-curate ([arXiv 2308.06259](https://arxiv.org/abs/2308.06259)) **[verified]**.
- For us **[estimate/judgement]**:
  - (a) Free, rule-built requests from SimpleStories metadata (2.1M), TinyStoriesInstruct headers (about 2.5M) and Cosmopedia `prompt` (about 6M).
  - (b) LLM-written requests for Gutenberg children's passages and SimpleStories. These carry the story's *own* names, odd objects and twist. They teach copying details from the request, which is the current failure.
  - Output is about 40–80 tokens per task against about 300 for a story, so it is about 4–6× cheaper per pair.
  - Verify every pair with rule checkers (names present, required words, length band) before use.

---

## 5. Pipeline

### 5.1 Dedup and filtering

- **datatrove** runs locally on CPU with `LocalPipelineExecutor` (`tasks`, `workers`). It has reader, filter, dedup and tokenizer blocks ([GitHub](https://github.com/huggingface/datatrove)) **[verified]**.
- MinHash defaults are 5-grams, 14 buckets × 8 hashes, 64-bit precision recommended ([source](https://raw.githubusercontent.com/huggingface/datatrove/main/src/datatrove/pipeline/dedup/minhash.py)) **[verified]**.
- Run exact dedup inside each set (TinyStories has 15% duplicates), then MinHash *across* sets: ajibawa against Cosmopedia, and TinyStories copies against each other.

### 5.2 Decontamination

- Cosmopedia: 10-gram overlap, then `difflib` ratio > 0.5 to drop **[verified]**.
- Recommended **[estimate]**: 8–13-gram overlap, plus MinHash, plus embedding cosine ≥0.85 for every training *request* against the 60 dev requests. Teacher prompts were seeded by us, so paraphrase leaks are the main risk.
- **The 120 sealed requests stay closed** (AGENTS.md). Any automated check against them needs Sumit's approval first.

### 5.3 Tokenizer and vocabulary

- Vocabulary scaling ([arXiv 2407.13623](https://arxiv.org/html/2407.13623)) **[verified]**: the optimum grows with compute. For 3B non-vocabulary parameters at compute-optimal training, the optimum is 37–43K. A 3B with 43K beat 32K (ARC-C 29.1→32.0) at 2.3e21 FLOPs. Even undertrained, 24K beat 32K.
- SmolLM2 uses 49,152 from 135M to 1.7B **[verified]**.
- Extrapolating, 0.3–1B fits **24K–32K** **[estimate]**. Train byte-level BPE on a weighted sample of the final mix. Keep it ≤65,535 for uint16 storage.
- Embedding share at 32,768 × 1,280 tied is about 42M, 8% of 500M **[estimate]**.
- Retrain the tokenizer once, before the scale-up. Changing it later invalidates every checkpoint.

### 5.4 Packing and masking

- Best-fit packing **[verified]**. Intra-document masking **[verified]**.
- The current trainer already packs whole documents and pads the tail **[project]**. For sequences of 1,024–2,048, add a block-diagonal attention mask, for example via `flex_attention` or varlen flash-attention **[unverified on T4/TPU]**.
- Put a source tag first in each document **[project-verified idea]**.

### 5.5 Storage on Kaggle and HF

- 20B tokens × 2 bytes = **40 GB**. 30B = **60 GB** **[estimate]**.
- **Kaggle**: 200 GB per dataset (NeurIPS hosting guide, [link](https://neurips.cc/Conferences/2025/DataHostingGuidelines)) **[secondary]**. The private quota is between 100 and 200 GB by different sources **[secondary/unverified]**. Kaggle's own docs pages did not render.
  - Notebook `/kaggle/working` is about 20 GB, with 12 h GPU and 9 h TPU sessions **[unverified]**. TPU VM disk is unknown **[unverified]**.
  - **Measure with `df -h` and `free -g` in a CPU and a TPU session; these need no optimizer step.** Store data as 1–2 GB uint16 shards in Kaggle private datasets, which mount read-only and do not use working disk **[secondary]**.
- **HF**: free private storage is 100 GB ([storage limits](https://huggingface.co/docs/hub/storage-limits)) **[verified]**. Free-user rate limits are 1,000 API, 5,000 resolver and 200 page requests per 5 minutes; always pass `HF_TOKEN` ([rate limits](https://huggingface.co/docs/hub/rate-limits)) **[verified]**. An egress allowance exists, but no free-tier figure is published **[verified that it is absent]**.
  - Streaming FineWeb-Edu inside a Kaggle job works but is fragile. **Tokenize once on Kaggle CPU sessions, keep a sha256 manifest (the project already does), and train from local shards.**

---

## 6. Recommended mixes

Assumptions: 32K BPE; WSD schedule; anneal = LR decay to 0; source tags; document masking. Epoch counts are in brackets and must stay ≤4.

**Compute sanity check [estimate]**:
- 500M × 20B tokens ≈ 6e19 FLOPs. That is about 127 TPU v5e-8 hours at 30% MFU (about 6–7 weeks of 20 h), or about 420 hours on two T4s at 30%.
- 1B × 30B ≈ 1.8e20 FLOPs, about 380 TPU hours (about 19 weeks). **The 1B plan is probably out of reach on free quota in 2027 H1.**
- Prove the 500M first, and Sumit approves each long run.

### (a) 500M on 20B tokens

**Phase 1, stable LR, 0–16B (80%)**

| Share | Tokens | Source |
|---|---|---|
| 32.5% | 5.2B | FineWeb-Edu dedup (≥3) [0.02] |
| 10% | 1.6B | DCLM-baseline filtered by the FineWeb-Edu classifier score ≥1 [≪1] |
| 7% | 1.1B | Cosmopedia v2 non-story (children and middle-school textbooks, WikiHow) [0.05] |
| 3% | 0.5B | FineWiki simple [×3, about 0.15B] + FineWiki en sample |
| 20% | 3.2B | Cosmopedia v1 stories + v2 story formats [≈0.5 of ≈6.9B] |
| 10% | 1.6B | Gutenberg fiction (children's upsampled ×2, the rest from PG-19 / Common Pile) [≤1] |
| 7.5% | 1.2B | SimpleStories [2] |
| 5% | 0.8B | TinyStories GPT-4 clean [1.5] |
| 5% | 0.8B | Request→story formatted: TinyStoriesInstruct [≈1] + Cosmopedia `prompt`→`text` |

Totals: general 52.5%, narrative 42.5%, instruction-shaped 5%.

**Phase 2, decay to 0, 16–20B (20%)**

| Share | Tokens | Source |
|---|---|---|
| 45% | 1.8B | Children's stories: SimpleStories 0.6B [total 3], TinyStories clean 0.5B [total ≈2.5], Cosmopedia story_children 0.4B, Gutenberg children's 0.3B |
| 15% | 0.6B | Request→(plan)→story: SimpleStories metadata templates, TinyStoriesInstruct, backtranslated pairs (§4.5), the 10K Qwen3-14B pairs [≤4] |
| 10% | 0.4B | Other narrative: Cosmopedia general stories, Gutenberg fiction |
| 30% | 1.2B | General replay: FineWeb-Edu score ≥4 (unseen), Cosmopedia v2 children's textbooks, FineWiki simple |

**Phase 3, SFT**: 50K–200K verified request→story pairs (about 30–100M tokens), 2–4 epochs, loss on the story only, held-out dev, decontaminated.

### (b) 1B on 30B tokens

- **Phase 1 (0–25B, 83%)**: general 55% (FineWeb-Edu 35%, DCLM 10%, Cosmopedia v2 7%, FineWiki 3%), narrative 40% (Cosmopedia stories 18%, Gutenberg 10%, SimpleStories 6% [2.5], TinyStories 4% [2]), instruction-shaped 5%. The bigger model has more capacity for facts, so it gets more general text **[judgement]**.
- **Phase 2 (25–30B, 17%)**: children's stories 45%, request→story 20%, other narrative 10%, general replay 25%. The 1B anneal holds 5B tokens, so add rephrased "explain as a children's story" FineWeb-Edu (about 0.3–0.5B from a ≤2B rephraser, §4.3) inside the general share.
- **Phase 3**: the same SFT.

### Before the big run (the data-science part)

1. Proxy sweep (RegMix-style): 5–8 mixes at about 60–125M parameters on 1–2B tokens. Score with story validation loss, dev-request adherence and a general validation loss.
2. Microanneals (OLMo 2 / Llama 3 style): take one mid-training proxy checkpoint, anneal 30% candidate + 70% base for about 0.3B tokens, and keep the sources that move dev adherence.
3. Change one thing at a time (AGENTS.md).

---

## 7. Summary table

Licences come from the HF API/cards unless noted. Tokens are estimates for a 32K BPE.

| Dataset ID | Docs | Tokens (est.) | Licence | Use |
|---|---|---|---|---|
| `karpathy/tinystories-gpt4-clean` | 2,732,634 | 0.52B | CDLA-Sharing-1.0 | pretrain + anneal |
| `roneneldan/TinyStories` (v1) | 2,141,709 | 0.45B | CDLA-Sharing-1.0 | avoid (dups, GPT-3.5); use the clean v2 |
| `roneneldan/TinyStoriesInstruct` | about 2.5M pairs (22M lines) | 0.6B | none stated (parent CDLA) | instruction-shaped pretrain, anneal |
| `SimpleStories/SimpleStories` | 2,137,067 | 0.6B | MIT | pretrain + anneal; metadata→requests |
| `HuggingFaceTB/cosmopedia` `stories` | 4,992,964 | 3.4B (children 0.64B) | Apache-2.0 | pretrain; children in anneal; prompts→SFT |
| `HuggingFaceTB/smollm-corpus` `cosmopedia-v2` | 39,134,000 | 28B (stories about 3.5B) | ODC-BY | pretrain (stories + textbooks) |
| `common-pile/project_gutenberg` + `pg_catalog.csv` filter | 71,810 (9,454 children's) | 6.5B (children's about 0.55B) | public domain (US) | pretrain; children's in anneal |
| `deepmind/pg19` | 28,752 | about 2.6B | Apache-2.0 | pretrain (overlaps Common Pile) |
| `storytracer/LoC-PD-Books` | 140,000 | about 10B | CC0 | optional long text; OCR noise |
| `ajibawa-2023/Children-Stories-Collection` | 896,668 | about 0.35B | Apache-2.0 (generator unstated) | optional after dedup |
| `eventvoid/fairy-tales-250k` | 250,000 | about 17M | MIT | tiny SFT seed only |
| `euclaise/writingprompts` | 303,358 | about 0.25B | "MIT" label over Reddit text | **avoid** |
| ROCStories | 98,159 | about 6M | free with a form | eval / avoid |
| `WorkInTheDark/FairytaleQA` | 278 stories | — | Apache-2.0 | eval |
| `cam-cst/cbt` | — | — | GFDL | skip |
| `HuggingFaceFW/fineweb-edu` | 1.53B rows | 1.3T | ODC-BY | pretrain (general core) |
| `mlfoundations/dclm-baseline-1.0` | 3.0B | 4T | CC-BY-4.0 | pretrain (commonsense) |
| `HuggingFaceFW/finewiki` (`simple`, `en`) | 265,299 / 6.6M | about 0.05B / about 5B | CC-BY-SA-4.0 + GFDL | pretrain, small |
| `HuggingFaceFW/finephrase` | 1.35B | 486B | ODC-BY | optional 0–5% |
| `allenai/dolmino-mix-1124` | — | 832.6B HQ pool | ODC-BY | optional source of HQ web |
| `nvidia/Nemotron-CC-v2` | — | about 6.6T | NVIDIA, gated | avoid |
| `LLM360/TxT360` | — | about 5T | ODC-BY | not needed |
| Claude/Gemini-written creative sets (§1.1) | — | — | — | **forbidden** |
| Project's Qwen3-14B request→plan→story pairs | about 10,000 | about 5M | Apache-2.0 generator | SFT + anneal [≤4] |

## 8. Open items (unverified)

- Kaggle's own numbers: per-dataset and private quota, `/kaggle/working` size, TPU VM disk and RAM, session lengths, and whether the TPU is v5e-8 or v6e-8. Measure them in a CPU and a TPU session.
- T4 throughput of ≤2B rephrasers on vLLM. Whether Qwen3.6-35B-A3B or Qwen4-35B-A3B AWQ runs well on two T4s (one report says Qwen3.6-35B-A3B-AWQ collapsed on a 2080 Ti).
- Mixtral licence text. Mistral free-tier terms. HF free egress allowance.
- Whether OpenSubtitles and CHILDES terms allow model training (only matters if BabyLM data is used).
- Optimal vocabulary for this exact mix: test 16K against 32K in the proxy sweep.
