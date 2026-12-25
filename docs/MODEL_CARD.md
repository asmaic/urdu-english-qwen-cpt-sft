---
language: [ur, en]
license: cc-by-nc-sa-4.0
base_model: Qwen/Qwen2.5-0.5B
library_name: transformers
pipeline_tag: text-generation
tags: [urdu, bilingual, continual-pretraining, lora, sft, chatml]
---

# Qwen2.5-0.5B Urdu-English (CPT → SFT)

A 0.5B bilingual assistant for Urdu and English, made for CS 417 (Large Language Models) by Asma Imran and Fatima tuz Zahra.
This is the **final model** of the project: Qwen2.5-0.5B (base) → continual pre-training on 12 M tokens (75% Urdu from our own
corpus, 25% English FineWeb-Edu replay) → supervised fine-tuning on 21,420 Urdu/English ChatML conversations. LoRA (rank 64) was used for both stages and merged into the weights.
During SFT the embedding rows of `<|im_start|>` and `<|im_end|>` were also trained: in the base model they are untrained, and
without this the model never ends its turn.

Code, data card and report: https://github.com/asmaic/urdu-english-qwen-cpt-sft

## Use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
name = "{user}/qwen2.5-0.5b-urdu-english-cpt-sft"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name)
messages = [
    {"role": "system", "content": "You are a helpful bilingual assistant. Reply in Urdu when the user writes in Urdu and in English when the user writes in English, unless the user asks for a specific language."},
    {"role": "user", "content": "پاکستان کا قومی شاعر کون ہے؟"},
]
enc = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
out = model.generate(**enc, max_new_tokens=200, do_sample=False, repetition_penalty=1.1)
print(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
```

Always pass the system prompt above: the model was trained with it.

## Results

60 bilingual evaluation prompts (QA, summarization, translation; Urdu and English), scored 1–5 by Qwen3-14B against reference answers.
Perplexity on held-out Urdu (our Assignment 1 corpus) and English (FineWeb-Edu) text.

| Model | Urdu PPL ↓ | English PPL ↓ | ARC-Easy ↑ | Judge (1–5) ↑ | Right language |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B (base) | 13.4 | 14.4 | 58.6% | 1.81 | 65% |
| Qwen2.5-0.5B-Instruct (its own system prompt) | 14.4 | 15.2 | 59.3% | 2.11 | 88% |
| Direct SFT (no CPT), `{user}/qwen2.5-0.5b-urdu-english-direct-sft` | 8.4 | 16.5 | 64.9% | 2.61 | 98% |
| **CPT → SFT, `{user}/qwen2.5-0.5b-urdu-english-cpt-sft`** | **6.5** | 16.5 | 64.9% | **2.69** | **98%** |

## Limitations

A 0.5B model hallucinates facts, even well-known ones, in fluent Urdu: in our evaluation it named Muhammad Ali Jinnah as
Pakistan's national poet and gave his birth year as 1947. It sometimes repeats itself in long answers, and in one of 60
test prompts it translated an English sentence into Chinese instead of Urdu. The judge score (1–5) rewards fluency, so it
overstates correctness, which stays below 2 / 5 on its own.
Its Urdu is much better than the base model's but still makes grammar and word-choice mistakes. It is not safety-tuned beyond the
instruction data. Training data includes XL-Sum (CC BY-NC-SA), so use is limited to research and teaching.
