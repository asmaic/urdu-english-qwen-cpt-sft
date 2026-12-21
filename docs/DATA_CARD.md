# Data card

All numbers come from `results/cpt_clean_stats.json` and `results/sft_stats.json`, which the preparation scripts write.

## 1. Continual pre-training (CPT) corpus

### Urdu: our Assignment 1 corpus, cleaned again

Assignment 1 built a 964 MB Urdu corpus from CC-100 (web), Urdu Wikipedia and 18,950 express.pk news articles we scraped
ourselves. It was normalized, line-deduplicated and split 98/1/1 by document. Its data card listed three gaps, and
`src/prepare_cpt.py` closes them:

| Step | Why | Removed |
|---|---|---:|
| HTML tags and entities | markup that survived scraping (`<p>`, `&nbsp;`) | 25,609 chars |
| URLs and e-mail addresses | carry no language, and e-mails are personal data | 112,982 chars |
| Malformed Unicode | U+FFFD replacement characters, private-use and unassigned code points | 6,324 chars |
| Noise runs | `-------`, `۔۔۔۔۔`, `!!!!!` cut to 3 characters (a known gap in Assignment 1) | 62,058 chars |
| Re-normalization | the Assignment 1 normalizer run again after the steps above | 9,522 chars |
| Short or non-Urdu documents | under 200 characters or under 70% Urdu letters after cleaning | 274 docs |
| **Near-duplicates** | MinHash LSH, 5-word shingles, Jaccard ≥ 0.8; Assignment 1 only removed exact copies | **395 docs** (319,204 chars) |
| **Decontamination** | validation documents that are near-duplicates of a training document | **12 val docs** |

| | Documents | Characters | Words |
|---|---:|---:|---:|
| Assignment 1 train split (input) | 316,781 | 533.8 M | 112.7 M |
| After cleaning | 316,112 | 533.2 M | |
| Shuffled subset uploaded for training | 70,728 | 120.0 M | 25.3 M |
| Urdu validation (Assignment 1 val split) | 3,259 of 3,274 (12 dropped as near-copies of training documents, 3 as too short or not Urdu) | | |

The training runs read only part of the uploaded subset: the main run (cpt-75) uses 9 M Urdu tokens, about 2.9 M words at
Qwen's 3.12 tokens per word.

Only 0.12% of documents were near-duplicates, because Assignment 1's line-level dedup had already removed most repeated
text. The bigger effect is on validation: 12 validation documents had a near-copy in training and would have made the
perplexity look better than it is.

**How Qwen reads Urdu.** Qwen's tokenizer needs 3.12 tokens per Urdu word but 1.36 per English word (measured on the
validation sets), so Urdu costs it 2.3x as much compute and context. Our Assignment 1 tokenizer used 1.16 tokens per Urdu word. We
kept Qwen's tokenizer: a new vocabulary would need its embeddings learned from scratch, which our compute budget
cannot do, and the CPT already teaches the model to use its existing Urdu tokens better.

### English replay buffer: FineWeb-Edu

| | Documents | Characters | Words |
|---|---:|---:|---:|
| Training pool (`HuggingFaceFW/fineweb-edu`, `sample-10BT`, streamed) | 32,654 | 160.0 M | 26.0 M |
| Validation (the first 1,000 documents of the stream, never used for training) | 1,000 | | |

Documents under 500 characters were skipped. Licence: ODC-BY.

### The mix

`src/train_cpt.py` mixes by **token count**. Each run sees the same 12 M tokens; only the Urdu share changes:

| Run | Urdu tokens | English tokens | Purpose |
|---|---:|---:|---|
| cpt-75 | 9 M | 3 M | main model (25% replay, inside the 20-30% the brief asks for) |
| cpt-100 | 12 M | 0 | ablation: no replay |
| cpt-50 | 6 M | 6 M | ablation: heavy replay |

Each 1,024-token block comes from one language, and the blocks are shuffled together with seed 42.

## 2. Instruction-tuning (SFT) data

`src/prepare_sft.py`, 21,420 training and 437 validation conversations; 11,848 (55%) are in Urdu, and 1,137 are two-turn chats, so the conversations hold 22,557 examples.

| Source | Language | Examples (train) | Licence |
|---|---|---:|---|
| `large-traversaal/urdu-instruct`: QA, reasoning, generation, classification, sentiment, ethics, translation (~1,080 each) | Urdu | 7,446 | CC BY-SA 4.0 |
| `CohereForAI/aya_dataset`, Urdu (human-written) | Urdu | 530 | Apache-2.0 |
| `Telugu-LLM-Labs/urdu_alpaca_yahma_cleaned_filtered` (machine-translated Alpaca) | Urdu | 2,936 | derived from Alpaca-cleaned, CC BY 4.0 |
| XL-Sum Urdu, train split (BBC Urdu article → summary) | Urdu | 1,470 | CC BY-NC-SA 4.0 |
| `yahma/alpaca-cleaned` | English | 5,899 | CC BY 4.0 |
| `CohereForAI/aya_dataset`, English (human-written) | English | 1,351 | Apache-2.0 |
| XL-Sum English, train split | English | 972 | CC BY-NC-SA 4.0 |
| FLORES-200 **dev** split, both directions | both | 1,953 | CC BY-SA 4.0 |

Processing: Urdu text goes through the Assignment 1 normalizer. The English labels "Reasoning:" and "Answer:" in
urdu-instruct answers become وضاحت: and جواب:, so the model does not learn to switch language mid-answer. Exact-duplicate prompts are removed. Every
example gets the same bilingual system prompt (`src/chat_format.py`). Conversations longer than 1,536 tokens are
dropped rather than truncated, so no answer is cut off. **Decontamination:** an example is removed if its prompt or answer contains the
text of an evaluation prompt or reference (1 example removed: an Alpaca copy of "What is the capital of Australia?").

## 3. Evaluation set (60 prompts)

`data/eval_prompts.jsonl`, built by `src/make_eval_set.py`. None of it is used for training.

| Task | Urdu prompt | English prompt | Source | Reference answer |
|---|---:|---:|---|---|
| Question answering | 10 | 10 | written by us | written by us |
| Summarization | 10 | 10 | XL-Sum **test** split, articles ≤ 1,500 characters | the BBC summary |
| Translation | 10 (Urdu → English) | 10 (English → Urdu) | FLORES-200 **devtest** | the professional translation |

## Known limitations

- The Urdu CPT text is mostly web and Wikipedia (from Assignment 1), so conversational and literary Urdu are rare.
- Two Urdu instruction sources are machine-translated or LLM-generated, so some answers are stiff or contain translation errors.
- XL-Sum is non-commercial (CC BY-NC-SA), so the trained models are for research and teaching only.
- express.pk text is used for training only and is not republished. The data files are not in this repository.
