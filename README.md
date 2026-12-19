# Urdu–English Mini Assistant

**Qwen2.5-0.5B taught to read Urdu (continual pre-training) and to chat in Urdu and English (instruction tuning).**
CS 417 Large Language Models, semester project · Asma Imran (481920), Fatima tuz Zahra (478087)

![pipeline](docs/pipeline.svg)

<!--RESULTS-->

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
| `kaggle/pipeline/run.py` | the exact GPU run: 5 trainings + evaluation on Kaggle's free 2× T4 |
| `report/` | technical report (`report.pdf`, built from `report.html`) and its figures |
| `docs/` | data card, model card, pipeline diagram |
| `results/` | every number in the report: perplexities, all model answers, all judge scores, training logs |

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
