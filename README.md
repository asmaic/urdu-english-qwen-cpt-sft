# Urdu–English Mini Assistant

**Qwen2.5-0.5B taught to read Urdu (continual pre-training) and to chat in Urdu and English (instruction tuning).**
CS 417 Large Language Models, semester project · Asma Imran (481920), Fatima tuz Zahra (478087)

![pipeline](docs/pipeline.svg)

## Results

| Model | Urdu perplexity ↓ | English perplexity ↓ | Judge score (1–5) ↑ | Answers in the requested language |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B (base) | 13.4 | 14.4 | 1.81 | 65% |
| Qwen2.5-0.5B-Instruct, its own system prompt | 14.4 | 15.2 | 2.11 | 88% |
| Direct SFT (no CPT) | 8.4 | 16.5 | 2.61 | 98% |
| **CPT → SFT (ours)** | **6.5** | 16.5 | **2.69** | **98%** |

Judge: Qwen3-14B scoring 60 bilingual prompts (QA, summarization and translation in Urdu and English) against reference answers.

- **Q1, more Urdu in CPT vs English:** Urdu perplexity falls with every step up in Urdu share (6.2 → 5.8 → 5.5 for 50/75/100%), but English only
  suffers without replay: going from the 75% run to 100% Urdu, English perplexity rises from 14.4 to 16.0 and ARC-Easy falls from 62.5% to 58.4%.
  A 25% English replay buffer keeps English where it was (base model: 14.4) for 0.27 points of Urdu perplexity (5.8 vs 5.5).
- **Q2, CPT → SFT vs direct SFT:** 23% lower Urdu perplexity (6.5 vs 8.4) and a lower SFT validation loss. The judge score is also higher,
  most of all on tasks that need an Urdu answer, but with 60 prompts that difference is within noise (95% CI [−0.11, +0.27]).
- **Bug found and fixed:** in base Qwen2.5-0.5B the `<|im_end|>` embedding is untrained, so LoRA-only SFT models never stop talking.
  Training those two embedding rows raised the share of answers that end on their own from 2% to 97%. See the report, section 6.
- **Judge checked by hand:** on a blind random sample of 30 answers, our own scores were within one point of the judge's on 24
  (Spearman 0.80), and slightly higher on average (2.23 vs 2.06). One annotator, so a small check.

### Words used in this project

| Term | Meaning |
|---|---|
| Token | The piece of text a model reads at a time. Qwen splits an average Urdu word into about 3.1 tokens and an English word into about 1.4. |
| Perplexity (PPL) | How "surprised" the model is by real text it has not seen. Lower is better: 10 means it is, on average, hesitating between about 10 likely next tokens. |
| CPT, continual pre-training | Stage 2: keep the model's original next-word training going, but on mostly Urdu text. |
| Replay buffer | English text mixed back into CPT (25% here) so the model does not forget English ("catastrophic forgetting"). |
| SFT, supervised fine-tuning | Stage 3: train on example conversations so the model answers instead of continuing the text. |
| LoRA | Training small add-on matrices (7% of the size of the model) instead of all 494 M weights. Cheap enough for a free GPU. |
| ARC-Easy | A multiple-choice school-science test in English, used here to check that English knowledge is not lost. |
| LLM-as-a-Judge | A larger AI model (Qwen3-14B) grades each answer 1–5 for correctness, fluency and following the instruction, against a reference answer. |
| 95% CI (confidence interval) | The range the true difference very likely lies in. If it includes 0, the difference could be chance. |

Full write-up: [report/report.pdf](report/report.pdf). The demo's Results tab shows every answer with its judge score:

![Results tab of the demo](docs/dashboard.png)

## Models on the Hugging Face Hub

| Repository | What it is |
|---|---|
| [asmaimran/qwen2.5-0.5b-urdu-english-cpt-sft](https://huggingface.co/asmaimran/qwen2.5-0.5b-urdu-english-cpt-sft) | **final model**: CPT (75% Urdu) → SFT, merged weights |
| [asmaimran/qwen2.5-0.5b-urdu-english-direct-sft](https://huggingface.co/asmaimran/qwen2.5-0.5b-urdu-english-direct-sft) | Q2 ablation: SFT on the base model, no CPT |
| [asmaimran/qwen2.5-0.5b-urdu-cpt-lora](https://huggingface.co/asmaimran/qwen2.5-0.5b-urdu-cpt-lora) | Q1: the three CPT LoRA adapters (50%, 75%, 100% Urdu) |

Each model card has a usage example. Always pass the bilingual system prompt from `src/chat_format.py`: the models were trained with it.

## What is in this repository

| Path | What it does |
|---|---|
| `src/a1_bin_to_text.py` | rebuilds the Assignment 1 Urdu corpus from its token file (lossless, byte-level BPE) |
| `src/prepare_cpt.py` | **Stage 1a**: cleans the Urdu corpus (HTML, URLs, broken Unicode, noise runs, MinHash near-duplicates, validation decontamination) and collects the English replay buffer (FineWeb-Edu) |
| `src/prepare_sft.py` | **Stage 1b**: bilingual instruction data in chat format (8 open sources, 21k conversations, decontaminated against the eval set) |
| `src/make_eval_set.py` | the 60-prompt bilingual evaluation set → `data/eval_prompts.jsonl` |
| `src/train_cpt.py` | **Stage 2**: continual pre-training with LoRA; the Urdu/English mix is set by token count |
| `src/train_sft.py` | **Stage 3**: SFT with TRL on ChatML conversations, loss on assistant tokens only |
| `src/eval_ppl.py` | **Stage 4a**: Urdu and English perplexity, ARC-Easy accuracy |
| `src/eval_generate.py` | **Stage 4b**: every model answers the 60 prompts (greedy decoding) |
| `src/eval_judge.py` | **Stage 4c**: LLM-as-a-Judge (Qwen3-14B, 4-bit) scores each answer 1–5 against a reference |
| `src/make_figures.py` | results → `results/summary.json` and the report figures |
| `src/push_to_hub.py` | uploads the models to the Hugging Face Hub |
| `app/` | Gradio demo: chat, side-by-side comparison, results dashboard, plain-language explainer |
| `kaggle/pipeline/run.py` | GPU session 1 on Kaggle's free 2× T4: the 3 CPT runs, 2 SFT runs and the evaluation |
| `kaggle/sft-rerun/run.py` | GPU session 2: both SFT runs again with the `<\|im_end\|>` fix (see the report, section 6), then re-evaluation |
| `report/` | technical report (`report.pdf`, built from `report.html`), its figures, and the presentation slides (`slides.pdf`) |
| `docs/` | data card, model card, pipeline diagram |
| `results/` | every number in the report: perplexities, all model answers, all judge scores, training logs; `kaggle_logs/` has the raw Kaggle session logs, including the 50-step check of the stop-token fix |

## Run the demo

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app/app.py          # opens http://127.0.0.1:7860
```

The demo loads the models from `models/` if they are there, otherwise from the Hugging Face Hub. It runs on a laptop
(Apple M2, 8 GB): a 0.5B model needs about 1 GB in half precision.

## Reproduce everything

```bash
# Stage 1: data (CPU, about 15 minutes; needs the Assignment 1 folder)
python src/a1_bin_to_text.py --a1 ../assignment/urdu-bpe --split train
python src/prepare_cpt.py   --a1 ../assignment/urdu-bpe
python src/make_eval_set.py
python src/prepare_sft.py

# Stages 2-4: on a GPU. We used Kaggle (2x T4): upload the data and code as two private datasets, then push the kernel
KAGGLE_USER=<you> sh kaggle/stage_upload.sh
kaggle kernels push -p kaggle/pipeline --accelerator NvidiaTeslaT4
kaggle kernels output <you>/uq-pipeline -p kaggle_output

# or run the stages yourself, e.g.
python src/train_cpt.py --urdu-ratio 0.75 --tokens 12000000 --out out/cpt-75
python src/train_sft.py --base out/cpt-75/merged --out out/sft-cpt75
python src/eval_ppl.py --model ours=out/sft-cpt75/merged --out results/ppl.json
# GPU session 2 (SFT retrained with the <|im_end|> fix) is kaggle/sft-rerun, pushed the same way

# figures and report
python src/make_figures.py
python report/build.py
```

Every script has a fixed seed (42). Quick self-checks: `python src/normalize.py`, `python src/langid.py`,
`python src/prepare_cpt.py` (cleaning rules are asserted before it runs).

## Data and licences

See [docs/DATA_CARD.md](docs/DATA_CARD.md). The training data files are not in this repository. The express.pk news text from
Assignment 1 must not be republished, and the other sources can be downloaded again with the scripts above. XL-Sum is
CC BY-NC-SA, so the trained models are for research and teaching only.
